"""Zero-Docker OCI/docker-save image packager: base layer(s) + stripped wheel deps layer + /workspace app layer.

Supports both legacy CLI usage (`pack_torch.py slim.tar wheels app out.tar tag [--drop ...] [--keep-arch 80-89]`)
and v54 slimming features:
  --target-arch 89      Per-container smart CUDA fatbin strip (highest compatible cubin <= 89 in {80,86,89})
  --strip-elf-symtab    Zero non-ALLOC ELF .symtab/.strtab/.debug* verified outside all PT_LOAD segments
  --stubs-dir <dir>     Replace 8 unused NVIDIA .so libraries with verified ELF stubs
  --drop-wheel <pfx>    Skip wheel files starting with <pfx>
  --slim-base           Merge & strip slim.tar L0..L3 (drop apt/dpkg/perl/pip/docs/unused-stdlib) into 1 layer
  --bashrc <file>       Prepend snippet (e.g. v16/min/stop.bashrc) onto /etc/bash.bashrc with LF line endings
  --layer-format        raw (uncompressed layers), hybrid (gzipped base+deps + raw app), or gzip (gzipped all)
  --gzip-out <level>    Also emit <out>.gz at specified gzip level (e.g. 3)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fatbin_stat import entries  # noqa: E402

SITE = "usr/local/lib/python3.11/site-packages"
EPOCH = 1764720000
FATBIN_MAGIC = 0xBA55ED50

DEFAULT_STUB_MAP: dict[str, str] = {
    "nvidia/nccl/lib/libnccl.so.2": "libnccl.so.2",
    "nvidia/cusparse/lib/libcusparse.so.12": "libcusparse.so.12",
    "cusparselt/lib/libcusparseLt.so.0": "libcusparseLt.so.0",
    "nvidia/curand/lib/libcurand.so.10": "libcurand.so.10",
    "nvidia/cufft/lib/libcufft.so.11": "libcufft.so.11",
    "nvidia/cuda_nvrtc/lib/libnvrtc.so.12": "libnvrtc.so.12",
    "nvidia/nvjitlink/lib/libnvJitLink.so.12": "libnvJitLink.so.12",
    "nvidia/cuda_cupti/lib/libcupti.so.12": "libcupti.so.12",
}

CUDNN_KEEP_LIBS: dict[str, frozenset[str]] = {
    "off": frozenset({"libcudnn.so.9"}),
    "conv-nojit": frozenset({
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
    }),
    "conv": frozenset({
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
    }),
    "conv-heur": frozenset({
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
        "libcudnn_heuristic.so.9",
    }),
    "all": frozenset({
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn_adv.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
    }),
}

SLIM_BASE_DROP_PREFIXES = (
    "usr/share/doc/",
    "usr/share/man/",
    "usr/share/locale/",
    "usr/share/info/",
    "var/lib/apt/",
    "var/cache/",
    "var/lib/dpkg/",
    "var/log/",
    "usr/local/lib/python3.11/site-packages/pip",
    "usr/local/lib/python3.11/site-packages/setuptools",
    "usr/lib/x86_64-linux-gnu/perl",
    "usr/share/perl",
    "usr/share/zoneinfo/",
    "usr/share/ca-certificates/",
    "usr/share/common-licenses/",
    "usr/bin/perl",
    "usr/bin/apt",
    "usr/bin/sqv",
    "usr/bin/openssl",
    "usr/bin/dpkg",
    "usr/bin/localedef",
    "usr/lib/apt",
    "usr/lib/x86_64-linux-gnu/libapt",
    "usr/local/include/",
)

SLIM_BASE_DROP_SUBSTRINGS = (
    "python3.11/ensurepip",
    "python3.11/test/",
    "python3.11/idlelib",
    "python3.11/pydoc_data",
    "python3.11/lib2to3",
    "python3.11/tkinter",
    "python3.11/turtledemo",
    "python3.11/config-3.11",
)


class HashWriter(io.RawIOBase):
    def __init__(self, f) -> None:
        self.f = f
        self.h = hashlib.sha256()
        self.n = 0

    def writable(self) -> bool:
        return True

    def write(self, b: bytes | bytearray | memoryview) -> int:
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


def add_dirs(t: tarfile.TarFile, seen: set[str], path: str) -> None:
    parts = path.split("/")[:-1]
    for i in range(1, len(parts) + 1):
        d = "/".join(parts[:i])
        if d not in seen:
            seen.add(d)
            ti = tarfile.TarInfo(d)
            ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, EPOCH
            t.addfile(ti)


def add_bytes(t: tarfile.TarFile, seen: set[str], path: str, data: bytes, mode: int) -> None:
    add_dirs(t, seen, path)
    ti = tarfile.TarInfo(path)
    ti.size, ti.mode, ti.mtime = len(data), mode, EPOCH
    t.addfile(ti, io.BytesIO(data))


def parse_keep_arch(spec: str | None):
    if not spec:
        return None
    if "," in spec:
        arches = frozenset(int(v) for v in spec.split(",") if v.strip())
        return ("set", arches, max(arches))
    lo, hi = map(int, spec.split("-"))
    return ("range", (lo, hi), hi)


def fatbin_containers(data: bytes):
    pos = 0
    magic_b = struct.pack("<I", FATBIN_MAGIC)
    while True:
        k = data.find(magic_b, pos)
        if k < 0:
            return
        _ver, hsz, fsz = struct.unpack_from("<HHQ", data, k + 4)
        if hsz != 16 or fsz <= 0 or k + 16 + fsz > len(data):
            pos = k + 4
            continue
        e, end = k + 16, k + 16 + fsz
        items = []
        while e + 64 <= end:
            kind, _, ehsz, psz = struct.unpack_from("<HHIQ", data, e)
            (arch,) = struct.unpack_from("<I", data, e + 28)
            if ehsz < 64 or psz == 0 or e + ehsz + psz > end:
                break
            items.append((e + ehsz, psz, kind, arch))
            e += ehsz + psz
        yield items
        pos = end


def strip_fatbin(data: bytes, keep_spec, zero_all: bool = False) -> tuple[bytes, int]:
    b = bytearray(data)
    n = 0
    for off, size, kind, arch in entries(data):
        if zero_all:
            drop = True
        elif keep_spec[0] == "range":
            lo, hi = keep_spec[1]
            drop = (kind == 2 and not lo <= arch <= hi) or (kind == 1 and arch > hi)
        else:
            arches, hi = keep_spec[1], keep_spec[2]
            drop = (kind == 2 and arch not in arches) or (kind == 1 and arch > hi)
        if drop:
            b[off : off + size] = bytes(size)
            n += size
    return bytes(b), n


def strip_fatbin_target(
    data: bytes, target_sm: int, compat_arches: tuple[int, ...] = (80, 86, 89)
) -> tuple[bytes, int]:
    """Per-container smart strip for target_sm (e.g. 89 for RTX 4090 Ada).

    Within each fatbin container, keeps ONLY the single highest binary-compatible
    SASS cubin <= target_sm (so libtorch_cuda keeps sm_86 while libcublas/Lt
    keeps sm_89 where present, else sm_86, else sm_80 where sm_80-only exists).
    Drops PTX whenever a compatible cubin is present or arch > target_sm.
    """
    b = bytearray(data)
    zeroed = 0
    # Only architectures with the same major compute capability are binary-compatible for SASS cubins.
    major = target_sm // 10
    allowed = tuple(sorted(a for a in compat_arches if a <= target_sm and a // 10 == major))
    for items in fatbin_containers(data):
        cubin_arches = [arch for _, _, kind, arch in items if kind == 2 and arch in allowed]
        best_cubin = max(cubin_arches) if cubin_arches else None
        for off, size, kind, arch in items:
            if kind == 2:
                drop = arch != best_cubin
            elif kind == 1:
                drop = (best_cubin is not None) or (arch > target_sm)
            else:
                drop = False
            if drop:
                b[off : off + size] = bytes(size)
                zeroed += size
    return bytes(b), zeroed


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _parse_elf64_dyn(data: bytes):
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    if e_type != 3 or e_machine != 62:  # ET_DYN, EM_X86_64
        return None
    e_phoff, e_shoff = struct.unpack_from("<QQ", data, 32)
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", data, 54)
    if not e_phoff or not e_phnum or not e_shoff or not e_shnum or e_shstrndx >= e_shnum:
        return None
    if e_phentsize != 56 or e_shentsize != 64:
        return None
    phdrs = [list(struct.unpack_from("<IIQQQQQQ", data, e_phoff + i * 56)) for i in range(e_phnum)]
    shdrs = [list(struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * 64)) for i in range(e_shnum)]
    str_off = shdrs[e_shstrndx][4]
    names = []
    for sh in shdrs:
        end = data.find(b"\x00", str_off + sh[0])
        names.append(data[str_off + sh[0] : end].decode("utf-8", "replace") if end > 0 else "")
    return e_phoff, e_shoff, e_shstrndx, phdrs, shdrs, names


def _write_elf64_headers(b: bytearray, e_phoff: int, e_shoff: int, phdrs: list, shdrs: list) -> None:
    struct.pack_into("<QQ", b, 32, e_phoff, e_shoff)
    struct.pack_into("<H", b, 56, len(phdrs))
    struct.pack_into("<H", b, 60, len(shdrs))
    for i, ph in enumerate(phdrs):
        struct.pack_into("<IIQQQQQQ", b, e_phoff + i * 56, *ph)
    for i, sh in enumerate(shdrs):
        struct.pack_into("<IIQQQQIIQQ", b, e_shoff + i * 64, *sh)


def compact_fatbin_elf(
    data: bytes, target_sm: int, compat_arches: tuple[int, ...] = (80, 86, 89)
) -> tuple[bytes, int]:
    """Physically compact .nv_fatbin to target_sm while preserving ALL virtual addresses.

    Splits the enclosing PT_LOAD around the compacted .nv_fatbin and excises the dead
    tail bytes from the ELF file, keeping every code/rodata/data/eh_frame virtual address
    and every kept SASS cubin bit-for-bit identical to strip_fatbin_target().
    Falls back (returns (data, 0)) if any strict ELF safety invariant is not met.
    """
    parsed = _parse_elf64_dyn(data)
    if parsed is None:
        return data, 0
    e_phoff, e_shoff, _e_shstrndx, phdrs, shdrs, names = parsed
    sec_idx = {nm: i for i, nm in enumerate(names)}
    if ".nv_fatbin" not in sec_idx or ".nvFatBinSegment" not in sec_idx or ".rela.dyn" not in sec_idx:
        return data, 0

    fb_i = sec_idx[".nv_fatbin"]
    seg_i = sec_idx[".nvFatBinSegment"]
    rela_i = sec_idx[".rela.dyn"]

    fb_addr, fb_off, fb_sz = shdrs[fb_i][3], shdrs[fb_i][4], shdrs[fb_i][5]
    seg_addr, seg_off, seg_sz = shdrs[seg_i][3], shdrs[seg_i][4], shdrs[seg_i][5]
    rela_off, rela_sz = shdrs[rela_i][4], shdrs[rela_i][5]

    if fb_sz < 4 * 1024 * 1024 or seg_sz == 0 or seg_sz % 24 != 0:
        return data, 0

    enclosing_ph = None
    for idx, ph in enumerate(phdrs):
        if ph[0] == 1 and ph[2] <= fb_off and fb_off + fb_sz <= ph[2] + ph[5]:
            enclosing_ph = idx
            break
    if enclosing_ph is None:
        return data, 0

    L = phdrs[enclosing_ph]
    if L[3] - L[2] != fb_addr - fb_off or L[5] != L[6]:
        return data, 0

    if ".dynsym" in sec_idx:
        ds = shdrs[sec_idx[".dynsym"]]
        for i in range(ds[5] // 24):
            _, _, _, _, st_value, _ = struct.unpack_from("<IBBHQQ", data, ds[4] + i * 24)
            if fb_addr <= st_value < fb_addr + fb_sz:
                return data, 0

    n_seg = seg_sz // 24
    seg_dptrs: list[int] = []
    for i in range(n_seg):
        magic, ver, dptr, _fptr = struct.unpack_from("<IIQQ", data, seg_off + i * 24)
        if magic != 0x466243B1 or ver != 1 or not (fb_addr <= dptr < fb_addr + fb_sz):
            return data, 0
        seg_dptrs.append(dptr)

    rela_matches: list[tuple[int, int, int]] = []
    for i in range(rela_sz // 24):
        roff = rela_off + i * 24
        r_offset, r_info, r_addend = struct.unpack_from("<QQq", data, roff)
        if fb_addr <= r_addend < fb_addr + fb_sz:
            if (r_info & 0xFFFFFFFF) != 8:  # R_X86_64_RELATIVE
                return data, 0
            if not (seg_addr <= r_offset < seg_addr + seg_sz):
                return data, 0
            rel_in_seg = r_offset - seg_addr
            if rel_in_seg % 24 != 8:
                return data, 0
            entry_idx = rel_in_seg // 24
            if seg_dptrs[entry_idx] != r_addend:
                return data, 0
            rela_matches.append((roff, entry_idx, r_addend))
    if len(rela_matches) != n_seg:
        return data, 0

    major = target_sm // 10
    allowed = tuple(sorted(a for a in compat_arches if a <= target_sm and a // 10 == major))
    magic_b = struct.pack("<I", FATBIN_MAGIC)
    pos = fb_off
    fb_end = fb_off + fb_sz
    addr_map: dict[int, int] = {}
    new_fb = bytearray()

    while pos < fb_end:
        k = data.find(magic_b, pos, fb_end)
        if k < 0:
            break
        ver, hsz, fsz = struct.unpack_from("<HHQ", data, k + 4)
        if hsz != 16 or fsz <= 0 or k + 16 + fsz > fb_end:
            pos = k + 4
            continue
        old_vaddr = fb_addr + (k - fb_off)
        if len(new_fb) & 7:
            new_fb.extend(b"\x00" * (8 - (len(new_fb) & 7)))
        addr_map[old_vaddr] = fb_addr + len(new_fb)

        e, end = k + 16, k + 16 + fsz
        items = []
        while e + 64 <= end:
            kind, _, ehsz, psz = struct.unpack_from("<HHIQ", data, e)
            (arch,) = struct.unpack_from("<I", data, e + 28)
            if ehsz < 64 or psz == 0 or e + ehsz + psz > end:
                break
            items.append((e, ehsz, psz, kind, arch))
            e += ehsz + psz
        cubin_arches = [arch for _, _, _, kind, arch in items if kind == 2 and arch in allowed]
        best_cubin = max(cubin_arches) if cubin_arches else None

        kept_chunks = bytearray()
        for entry_off, ehsz, psz, kind, arch in items:
            if kind == 2:
                keep = arch == best_cubin
            elif kind == 1:
                keep = (best_cubin is None) and (arch <= target_sm)
            else:
                keep = True
            if keep:
                kept_chunks.extend(data[entry_off : entry_off + ehsz + psz])
        new_fb.extend(struct.pack("<IHHQ", FATBIN_MAGIC, ver, 16, len(kept_chunks)))
        new_fb.extend(kept_chunks)
        pos = end

    if set(seg_dptrs) != set(addr_map.keys()):
        return data, 0

    has_pt_phdr = any(ph[0] == 6 for ph in phdrs)
    first_sec_off = min(sh[4] for sh in shdrs if sh[4] > 0)
    phdr_in_place = (e_phoff + (len(phdrs) + 1) * 56) <= first_sec_off
    if not phdr_in_place and has_pt_phdr:
        return data, 0

    new_ph_bytes = (len(phdrs) + 1) * 56
    new_fb_end = fb_off + len(new_fb)
    if phdr_in_place:
        new_e_phoff = e_phoff
        need_end = new_fb_end
    else:
        new_e_phoff = _align_up(new_fb_end, 16)
        need_end = new_e_phoff + new_ph_bytes

    align = max(0x1000, L[7])
    for ph in phdrs:
        if ph[0] == 1 and ph[2] >= fb_end:
            align = max(align, ph[7])

    cut_start = _align_up(need_end, 0x1000)
    avail_cut = fb_end - cut_start
    delta = (avail_cut // align) * align
    if delta < 4 * 1024 * 1024:
        return data, 0
    cut_end = cut_start + delta
    if cut_end > fb_end or (cut_start <= e_shoff < cut_end):
        return data, 0

    b = bytearray(data)
    b[fb_off : fb_off + len(new_fb)] = new_fb
    b[fb_off + len(new_fb) : cut_start] = bytes(cut_start - (fb_off + len(new_fb)))
    for i, old_dptr in enumerate(seg_dptrs):
        struct.pack_into("<Q", b, seg_off + i * 24 + 8, addr_map[old_dptr])
    for roff, _entry_idx, old_dptr in rela_matches:
        struct.pack_into("<q", b, roff + 16, addr_map[old_dptr])

    L_lo = list(L)
    L_lo[5] = cut_start - L[2]
    L_lo[6] = cut_start - L[2]

    L_hi = list(L)
    L_hi[2] = cut_start
    L_hi[3] = L[3] + (cut_end - L[2])
    L_hi[4] = L[4] + (cut_end - L[2])
    L_hi[5] = (L[2] + L[5]) - cut_end
    L_hi[6] = (L[2] + L[6]) - cut_end

    new_phdrs = []
    for idx, ph in enumerate(phdrs):
        if idx == enclosing_ph:
            new_phdrs.append(L_lo)
            if L_hi[5] > 0:
                new_phdrs.append(L_hi)
            continue
        p = list(ph)
        if p[2] >= cut_end:
            p[2] -= delta
        new_phdrs.append(p)

    new_shdrs = []
    for idx, sh in enumerate(shdrs):
        s = list(sh)
        if idx == fb_i:
            s[5] = len(new_fb)
        elif s[4] >= cut_end:
            s[4] -= delta
        elif s[4] >= cut_start and s[1] != 8:  # SHT_NOBITS
            return data, 0
        new_shdrs.append(s)

    new_e_shoff = e_shoff - delta if e_shoff >= cut_end else e_shoff
    out = bytearray(b[:cut_start])
    out.extend(b[cut_end:])
    _write_elf64_headers(out, new_e_phoff, new_e_shoff, new_phdrs, new_shdrs)
    return bytes(out), delta


def compact_nonalloc_symtab_elf(data: bytes) -> tuple[bytes, int]:
    """Physically excise non-ALLOC .symtab/.strtab/.debug* gap outside all PT_LOAD segments."""
    parsed = _parse_elf64_dyn(data)
    if parsed is None:
        return data, 0
    e_phoff, e_shoff, e_shstrndx, phdrs, shdrs, names = parsed

    loads = [(ph[2], ph[2] + ph[5]) for ph in phdrs if ph[0] == 1 and ph[5] > 0]
    drop_indices = set()
    for idx, sh in enumerate(shdrs):
        if idx == e_shstrndx or idx == 0:
            continue
        sh_flags, sh_addr, sh_off, sh_sz = sh[2], sh[3], sh[4], sh[5]
        if (sh_flags & 2) != 0 or sh_addr != 0 or sh_sz == 0:
            continue
        if any(a < sh_off + sh_sz and sh_off < b for a, b in loads):
            continue
        nm = names[idx]
        if nm in (".symtab", ".strtab") or nm.startswith(".debug"):
            drop_indices.add(idx)

    if not drop_indices:
        return data, 0

    drop_start = min(shdrs[i][4] for i in drop_indices)
    drop_end = max(shdrs[i][4] + shdrs[i][5] for i in drop_indices)
    if drop_end - drop_start < 1024 * 1024:
        return data, 0

    for idx, sh in enumerate(shdrs):
        if idx in drop_indices or idx == 0 or sh[1] == 8 or sh[5] == 0:
            continue
        if sh[4] < drop_end and sh[4] + sh[5] > drop_start:
            return data, 0
    for ph in phdrs:
        if ph[5] > 0 and ph[2] < drop_end and ph[2] + ph[5] > drop_start:
            return data, 0
    if e_phoff < drop_end and e_phoff + len(phdrs) * 56 > drop_start:
        return data, 0
    if e_shoff < drop_end and e_shoff + len(shdrs) * 64 > drop_start:
        return data, 0

    align = 0x1000
    for ph in phdrs:
        if ph[0] == 1 and ph[2] >= drop_end:
            align = max(align, ph[7])

    cut_start = _align_up(drop_start, 0x1000)
    delta = ((drop_end - cut_start) // align) * align
    if delta < 1024 * 1024:
        return data, 0
    cut_end = cut_start + delta

    b = bytearray(data)
    for i in drop_indices:
        s0, s1 = shdrs[i][4], shdrs[i][4] + shdrs[i][5]
        b[s0:s1] = bytes(s1 - s0)

    new_phdrs = []
    for ph in phdrs:
        p = list(ph)
        if p[2] >= cut_end:
            p[2] -= delta
        new_phdrs.append(p)

    new_shdrs = []
    for idx, sh in enumerate(shdrs):
        s = list(sh)
        if idx in drop_indices:
            s[1] = 0  # SHT_NULL
            s[4] = 0
            s[5] = 0
            s[6] = 0
            s[7] = 0
        elif s[4] >= cut_end:
            s[4] -= delta
        new_shdrs.append(s)

    new_e_phoff = e_phoff - delta if e_phoff >= cut_end else e_phoff
    new_e_shoff = e_shoff - delta if e_shoff >= cut_end else e_shoff

    out = bytearray(b[:cut_start])
    out.extend(b[cut_end:])
    _write_elf64_headers(out, new_e_phoff, new_e_shoff, new_phdrs, new_shdrs)
    return bytes(out), delta


def strip_elf_nonalloc(data: bytes) -> tuple[bytes, int]:
    """Zero non-ALLOC ELF .symtab/.strtab/.debug* sections with zero PT_LOAD overlap.

    Preserves all ELF headers, PT_LOAD/PT_DYNAMIC segments, .dynsym/.dynstr, and offsets.
    """
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return data, 0
    e_phoff, e_shoff = struct.unpack_from("<QQ", data, 32)
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", data, 54)
    if not e_shoff or not e_shnum or e_shstrndx >= e_shnum:
        return data, 0
    loads: list[tuple[int, int]] = []
    for i in range(e_phnum):
        p_type, _pf, p_offset, _pv, _pp, p_filesz = struct.unpack_from(
            "<IIQQQQ", data, e_phoff + i * e_phentsize
        )
        if p_type == 1 and p_filesz > 0:
            loads.append((p_offset, p_offset + p_filesz))
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    str_off = secs[e_shstrndx][4]
    b = bytearray(data)
    removed = 0
    for idx, vals in enumerate(secs):
        if idx == e_shstrndx:
            continue
        sh_name, _sh_type, sh_flags, sh_addr, sh_offset, sh_size, *_ = vals
        if (sh_flags & 2) != 0 or sh_addr != 0 or sh_size == 0:
            continue
        if any(a < sh_offset + sh_size and sh_offset < b_end for a, b_end in loads):
            continue
        end = data.find(b"\x00", str_off + sh_name)
        nm = data[str_off + sh_name : end].decode("utf-8", "replace") if end > 0 else ""
        if nm in (".symtab", ".strtab") or nm.startswith(".debug"):
            b[sh_offset : sh_offset + sh_size] = bytes(sh_size)
            removed += sh_size
    return bytes(b), removed


def _should_drop_base_path(norm_path: str) -> bool:
    if any(norm_path.startswith(pfx) for pfx in SLIM_BASE_DROP_PREFIXES):
        return True
    if any(sub in norm_path for sub in SLIM_BASE_DROP_SUBSTRINGS):
        return True
    return False


def _norm_tar_path(name: str) -> str:
    p = name.lstrip("./")
    while "//" in p:
        p = p.replace("//", "/")
    return p.rstrip("/")


def extract_orig_bashrc(base_blobs: list[bytes]) -> bytes:
    for blob in reversed(base_blobs):
        raw = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as lt:
            for m in lt:
                if m.isfile() and _norm_tar_path(m.name) == "etc/bash.bashrc":
                    f = lt.extractfile(m)
                    if f is not None:
                        return f.read()
    raise RuntimeError("Missing etc/bash.bashrc in base image")


def pyc_relpath(py_path: str) -> str:
    d, fn = py_path.rsplit("/", 1) if "/" in py_path else ("", py_path)
    stem = fn[:-3]
    return f"{d}/__pycache__/{stem}.cpython-311.pyc" if d else f"__pycache__/{stem}.cpython-311.pyc"


def compile_pyc_bytes(src_bytes: bytes, container_path: str) -> bytes | None:
    """Compile Python 3.11 source bytes into deterministic UNCHECKED_HASH .pyc bytecode."""
    if sys.version_info[:2] != (3, 11):
        return None
    import importlib._bootstrap_external as _be
    import importlib.util as _iu

    try:
        code = compile(src_bytes, container_path, "exec", dont_inherit=True)
    except SyntaxError:
        return None
    src_hash = _iu.source_hash(src_bytes)
    return _be._code_to_hash_pyc(code, src_hash, checked=False)


def build_slimmed_base_layer(
    out_path: str,
    base_blobs: list[bytes],
    bashrc_prefix: bytes | None = None,
    precompile_paths: frozenset[str] | None = None,
) -> tuple[str, int]:
    """Merge slim.tar layers into 1 clean tar, dropping dead OS/Python bloat and optionally patching /etc/bash.bashrc."""
    # Replay layers in order so later layers override earlier entries and whiteouts apply cleanly.
    entries_map: dict[str, tuple[tarfile.TarInfo, bytes | None]] = {}
    order: list[str] = []
    dropped_bytes = 0
    dropped_files = 0

    for blob in base_blobs:
        raw = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as lt:
            for m in lt:
                p = _norm_tar_path(m.name)
                if not p:
                    continue
                base = p.rsplit("/", 1)[-1]
                parent = p.rsplit("/", 1)[0] if "/" in p else ""
                if base == ".wh..wh..opq":
                    pfx = parent + "/" if parent else ""
                    for k in list(entries_map.keys()):
                        if k.startswith(pfx) and k != parent:
                            entries_map.pop(k, None)
                    continue
                if base.startswith(".wh."):
                    target = f"{parent}/{base[4:]}" if parent else base[4:]
                    for k in list(entries_map.keys()):
                        if k == target or k.startswith(target + "/"):
                            entries_map.pop(k, None)
                    continue
                if _should_drop_base_path(p):
                    if m.isfile():
                        dropped_bytes += m.size
                        dropped_files += 1
                    continue
                payload = lt.extractfile(m).read() if m.isfile() else None
                ti = tarfile.TarInfo(p)
                ti.type = m.type
                ti.mode = m.mode
                ti.uid = m.uid
                ti.gid = m.gid
                ti.uname = m.uname
                ti.gname = m.gname
                ti.mtime = EPOCH
                if m.issym():
                    ti.linkname = m.linkname
                elif m.islnk():
                    ti.linkname = _norm_tar_path(m.linkname)
                if payload is not None:
                    ti.size = len(payload)
                if p not in entries_map:
                    order.append(p)
                entries_map[p] = (ti, payload)

    if bashrc_prefix is not None:
        orig = entries_map.get("etc/bash.bashrc", (None, b""))[1] or b""
        patched = bashrc_prefix.replace(b"\r\n", b"\n") + orig
        ti = tarfile.TarInfo("etc/bash.bashrc")
        ti.mode = 0o644
        ti.mtime = EPOCH
        ti.size = len(patched)
        if "etc/bash.bashrc" not in entries_map:
            order.append("etc/bash.bashrc")
        entries_map["etc/bash.bashrc"] = (ti, patched)

    written_files = 0
    pyc_count = 0
    pyc_bytes = 0
    seen_dirs: set[str] = set()
    with open(out_path, "wb") as f:
        hw = HashWriter(f)
        with tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as t:
            for p in order:
                if p not in entries_map:
                    continue
                ti, payload = entries_map[p]
                if ti.islnk() and ti.linkname not in entries_map:
                    continue
                if ti.isdir():
                    seen_dirs.add(p)
                if payload is not None:
                    t.addfile(ti, io.BytesIO(payload))
                    written_files += 1
                    if precompile_paths and p in precompile_paths and p.endswith(".py"):
                        pyc = compile_pyc_bytes(payload, "/" + p)
                        if pyc is not None:
                            add_bytes(t, seen_dirs, pyc_relpath(p), pyc, 0o644)
                            written_files += 1
                            pyc_count += 1
                            pyc_bytes += len(pyc)
                else:
                    t.addfile(ti)
    print(
        f"base layer (slimmed 4->1): files={written_files}, dropped={dropped_files} "
        f"({dropped_bytes / 1e6:.1f} MB), pyc={pyc_count} ({pyc_bytes / 1e6:.2f} MB), raw_tar={hw.n / 1e6:.1f} MB"
    )
    return hw.h.hexdigest(), hw.n


def wheel_layer(
    out: str,
    wheels: str,
    drops: list[re.Pattern[str]],
    keep_spec=None,
    zero_fatbins: tuple[re.Pattern[str], ...] = (),
    target_arch: int | None = None,
    strip_elf: bool = False,
    stubs_dir: str | None = None,
    drop_wheels: tuple[str, ...] = (),
    keep_nvrtc: bool = False,
    cudnn_mode: str | None = None,
    precompile_site: frozenset[str] | None = None,
    extra_stubs: dict[str, str] | None = None,
) -> tuple[str, int]:
    seen: set[str] = set()
    kept = dropped = zeroed = elf_zeroed = stub_saved = n_files = pyc_count = pyc_bytes = 0
    stubs_used: set[str] = set()
    active_stub_map = (
        {k: v for k, v in DEFAULT_STUB_MAP.items() if k != "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"}
        if keep_nvrtc
        else dict(DEFAULT_STUB_MAP)
    )
    extra_stub_map = dict(extra_stubs) if extra_stubs else {}
    cudnn_keep = CUDNN_KEEP_LIBS[cudnn_mode] if cudnn_mode is not None else None
    with open(out, "wb") as f:
        hw = HashWriter(f)
        with tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as t:
            for w in sorted(os.listdir(wheels)):
                if not w.endswith(".whl"):
                    continue
                if any(w.startswith(pfx) for pfx in drop_wheels):
                    dropped += os.path.getsize(os.path.join(wheels, w))
                    continue
                with zipfile.ZipFile(os.path.join(wheels, w)) as z:
                    for zi in z.infolist():
                        if zi.is_dir():
                            continue
                        name = zi.filename
                        m = re.match(r"[^/]+\.data/(purelib|platlib|scripts|headers|data)/(.*)", name)
                        if m:
                            if m[1] not in ("purelib", "platlib"):
                                continue
                            name = m[2]
                        if cudnn_keep is not None and name.startswith("nvidia/cudnn/lib/libcudnn"):
                            bn = name.rsplit("/", 1)[-1]
                            if bn not in cudnn_keep:
                                dropped += zi.file_size
                                continue
                        elif any(d.search(name) for d in drops):
                            dropped += zi.file_size
                            continue
                        mode = (zi.external_attr >> 16) & 0o777 or 0o644
                        if stubs_dir and name in active_stub_map:
                            stub_path = os.path.join(stubs_dir, active_stub_map[name])
                            data = open(stub_path, "rb").read()
                            mode = 0o755
                            stub_saved += max(0, zi.file_size - len(data))
                            stubs_used.add(name)
                        elif name in extra_stub_map:
                            data = open(extra_stub_map[name], "rb").read()
                            mode = 0o755
                            stub_saved += max(0, zi.file_size - len(data))
                        else:
                            data = z.read(zi)
                            if ".so" in name or name.startswith("torch/bin/"):
                                mode = 0o755
                            if ".so" in name:
                                z_all = any(p.search(name) for p in zero_fatbins)
                                if z_all:
                                    data, n = strip_fatbin(data, keep_spec, zero_all=True)
                                    zeroed += n
                                elif target_arch is not None:
                                    data, nc = compact_fatbin_elf(data, target_arch)
                                    if nc > 0:
                                        zeroed += nc
                                    else:
                                        data, n = strip_fatbin_target(data, target_arch)
                                        zeroed += n
                                elif keep_spec:
                                    data, n = strip_fatbin(data, keep_spec, zero_all=False)
                                    zeroed += n
                                if strip_elf:
                                    data, nc_e = compact_nonalloc_symtab_elf(data)
                                    if nc_e > 0:
                                        elf_zeroed += nc_e
                                    else:
                                        data, ne = strip_elf_nonalloc(data)
                                        elf_zeroed += ne
                        add_bytes(t, seen, f"{SITE}/{name}", data, mode)
                        kept += len(data)
                        n_files += 1
                        if precompile_site and name in precompile_site and name.endswith(".py"):
                            pyc = compile_pyc_bytes(data, f"/{SITE}/{name}")
                            if pyc is not None:
                                add_bytes(t, seen, f"{SITE}/{pyc_relpath(name)}", pyc, 0o644)
                                kept += len(pyc)
                                n_files += 1
                                pyc_count += 1
                                pyc_bytes += len(pyc)
    if stubs_dir:
        missing = set(active_stub_map.keys()) - stubs_used
        if missing:
            raise RuntimeError(f"Stubs not matched in wheels: {sorted(missing)}")
    print(
        f"deps layer: files={n_files}, kept={kept / 1e9:.2f} GB, dropped={dropped / 1e9:.2f} GB, "
        f"stub_saved={stub_saved / 1e9:.2f} GB, fatbin_zeroed={zeroed / 1e9:.2f} GB, "
        f"elf_symtab_zeroed={elf_zeroed / 1e6:.1f} MB, pyc={pyc_count} ({pyc_bytes / 1e6:.2f} MB)"
    )
    return hw.h.hexdigest(), hw.n


def app_layer(
    out: str,
    app: str,
    bashrc_data: bytes | None = None,
    allow_sleep: bool = False,
) -> tuple[str, int]:
    seen: set[str] = set()
    with open(out, "wb") as f:
        hw = HashWriter(f)
        with tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as t:
            if bashrc_data is not None:
                add_bytes(t, seen, "etc/bash.bashrc", bashrc_data, 0o644)
            for root, dirs, files in os.walk(app):
                dirs[:] = sorted(d for d in dirs if d != "__pycache__")
                for fn in sorted(files):
                    if fn in ("Dockerfile",) or fn.endswith(".pyc"):
                        continue
                    p = os.path.join(root, fn)
                    rel = os.path.relpath(p, app).replace(os.sep, "/")
                    data = open(p, "rb").read()
                    if rel == "run.py" and not allow_sleep:
                        if re.search(rb"time\.sleep\(\s*60", data):
                            raise RuntimeError(f"Refusing to pack time.sleep(60) in {p} (pass --allow-sleep to override)")
                    add_bytes(t, seen, f"workspace/{rel}", data, 0o644)
    return hw.h.hexdigest(), hw.n


def gzip_file(src_path: str, dst_path: str, level: int = 3) -> tuple[str, int]:
    with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
        hw = HashWriter(fout)
        with gzip.GzipFile(filename="", mode="wb", fileobj=hw, compresslevel=level, mtime=EPOCH) as gz:
            shutil.copyfileobj(fin, gz, length=4 * 1024 * 1024)
    return hw.h.hexdigest(), hw.n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slim")
    ap.add_argument("wheels")
    ap.add_argument("app")
    ap.add_argument("out")
    ap.add_argument("tag")
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--drop-wheel", action="append", default=[])
    ap.add_argument("--keep-arch", help="GPU arch range (80-89) or comma set (80,89)")
    ap.add_argument("--target-arch", type=int, help="Smart per-container single-arch target (e.g. 89 for RTX 4090)")
    ap.add_argument("--zero-fatbin", action="append", default=[])
    ap.add_argument("--strip-elf-symtab", action="store_true", help="Zero non-ALLOC ELF .symtab/.strtab/.debug*")
    ap.add_argument("--stubs-dir", help="Directory containing verified stub .so files (e.g. assets/stubs)")
    ap.add_argument("--keep-nvrtc", action="store_true", help="Keep real libnvrtc.so.12 (+ builtins) instead of stubbing")
    ap.add_argument("--cudnn-mode", choices=("off", "conv", "conv-heur", "all"), default=None, help="cuDNN 9 subset to keep (stripped via --target-arch)")
    ap.add_argument("--slim-base", action="store_true", help="Merge and strip slim.tar base layers into 1 layer")
    ap.add_argument("--bashrc", help="Path to bashrc snippet prepended to /etc/bash.bashrc")
    ap.add_argument("--layer-format", choices=("raw", "hybrid", "gzip"), default="raw")
    ap.add_argument("--compress-level", type=int, default=3)
    ap.add_argument("--gzip-out", type=int, default=0, help="If >0, also write <out>.gz at this gzip level")
    ap.add_argument("--env", action="append", default=[], help="Extra/override KEY=VAL container env vars")
    ap.add_argument("--post-sleep", type=int, default=None, help="Set ZM_POST_SLEEP_S=<N> post-output sleep seconds in container ENV")
    ap.add_argument("--allow-sleep", action="store_true")
    a = ap.parse_args()

    drops = [re.compile(d) for d in a.drop]
    zero_fatbins = tuple(re.compile(d) for d in a.zero_fatbin)
    keep_spec = parse_keep_arch(a.keep_arch)
    bashrc_prefix = open(a.bashrc, "rb").read() if a.bashrc else None

    tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(a.out)))
    try:
        t0 = time.time()
        with tarfile.open(a.slim) as s:
            man = json.load(s.extractfile("manifest.json"))[0]
            cfg = json.load(s.extractfile(man["Config"]))
            base_blobs = [s.extractfile(p).read() for p in man["Layers"]]

        base_layer_files: list[tuple[str, str | None, bytes | None]] = []
        base_diff_ids: list[str] = []
        app_bashrc_data: bytes | None = None

        if a.slim_base:
            bpath = os.path.join(tmp, "base.tar")
            bd, _ = build_slimmed_base_layer(bpath, base_blobs, bashrc_prefix=bashrc_prefix)
            base_diff_ids = [f"sha256:{bd}"]
            if a.layer_format in ("hybrid", "gzip"):
                bgz = os.path.join(tmp, "base.tar.gz")
                b_blob_sha, _ = gzip_file(bpath, bgz, level=a.compress_level)
                base_layer_files.append((b_blob_sha, bgz, None))
            else:
                base_layer_files.append((bd, bpath, None))
            cfg["rootfs"]["diff_ids"] = base_diff_ids
            cfg["history"] = [{"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "created_by": "pack_torch.py: slimmed python:3.11 base"}]
        else:
            for b in base_blobs:
                base_layer_files.append((hashlib.sha256(b).hexdigest(), None, b))
            if bashrc_prefix is not None:
                orig_bashrc = extract_orig_bashrc(base_blobs)
                app_bashrc_data = bashrc_prefix.replace(b"\r\n", b"\n") + orig_bashrc

        dpath, apath = os.path.join(tmp, "deps.tar"), os.path.join(tmp, "app.tar")
        dd, _ = wheel_layer(
            dpath,
            a.wheels,
            drops,
            keep_spec=keep_spec,
            zero_fatbins=zero_fatbins,
            target_arch=a.target_arch,
            strip_elf=a.strip_elf_symtab,
            stubs_dir=a.stubs_dir,
            drop_wheels=tuple(a.drop_wheel),
            keep_nvrtc=a.keep_nvrtc,
            cudnn_mode=a.cudnn_mode,
        )
        ad, _ = app_layer(apath, a.app, bashrc_data=app_bashrc_data, allow_sleep=a.allow_sleep)

        deps_blob_path, deps_blob_sha = dpath, dd
        app_blob_path, app_blob_sha = apath, ad
        if a.layer_format in ("hybrid", "gzip"):
            dgz = os.path.join(tmp, "deps.tar.gz")
            deps_blob_sha, _ = gzip_file(dpath, dgz, level=a.compress_level)
            deps_blob_path = dgz
        if a.layer_format == "gzip":
            agz = os.path.join(tmp, "app.tar.gz")
            app_blob_sha, _ = gzip_file(apath, agz, level=a.compress_level)
            app_blob_path = agz

        env_map: dict[str, str] = {}
        for e in cfg["config"].get("Env", []):
            if "=" in e:
                k, v = e.split("=", 1)
                env_map[k] = v
        env_map.update(
            {
                "NVIDIA_VISIBLE_DEVICES": "all",
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
            }
        )
        if a.cudnn_mode is not None:
            env_map["ZM_CUDNN"] = "0" if a.cudnn_mode == "off" else "1"
        if a.post_sleep is not None:
            if a.post_sleep < 0:
                raise ValueError("--post-sleep must be >= 0")
            env_map["ZM_POST_SLEEP_S"] = str(a.post_sleep)
        for item in a.env:
            if "=" not in item:
                raise ValueError(f"Invalid --env {item!r}, expected KEY=VAL")
            k, v = item.split("=", 1)
            env_map[k] = v
        env = [f"{k}={v}" for k, v in env_map.items()]

        cfg["config"].update(Env=env, Cmd=["python3", "/workspace/run.py"], WorkingDir="/workspace", Entrypoint=None)
        cfg["rootfs"]["diff_ids"] += [f"sha256:{dd}", f"sha256:{ad}"]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cfg["created"] = now
        cfg.setdefault("history", []).extend(
            [
                {"created": now, "created_by": "pack_torch.py: python deps from wheels"},
                {"created": now, "created_by": "pack_torch.py: /workspace app"},
            ]
        )
        cb = json.dumps(cfg, separators=(",", ":")).encode("utf-8")
        cid = hashlib.sha256(cb).hexdigest()

        layers: list[str] = []
        with tarfile.open(a.out, "w", format=tarfile.PAX_FORMAT) as o:
            def put(name: str, data: bytes | None = None, path: str | None = None) -> None:
                ti = tarfile.TarInfo(name)
                ti.mtime, ti.mode = EPOCH, 0o644
                if path is not None:
                    ti.size = os.path.getsize(path)
                    with open(path, "rb") as f:
                        o.addfile(ti, f)
                else:
                    assert data is not None
                    ti.size = len(data)
                    o.addfile(ti, io.BytesIO(data))

            for blob_sha, blob_path, blob_bytes in base_layer_files:
                n = f"blobs/sha256/{blob_sha}"
                put(n, data=blob_bytes, path=blob_path)
                layers.append(n)
            for blob_sha, blob_path in ((deps_blob_sha, deps_blob_path), (app_blob_sha, app_blob_path)):
                n = f"blobs/sha256/{blob_sha}"
                put(n, path=blob_path)
                layers.append(n)
            put(f"blobs/sha256/{cid}", data=cb)
            put("manifest.json", data=json.dumps([{"Config": f"blobs/sha256/{cid}", "RepoTags": [a.tag], "Layers": layers}]).encode())
            put("repositories", data=json.dumps({a.tag.split(":")[0]: {a.tag.split(":")[1]: cid}}).encode())
        print(f"wrote {a.out} {os.path.getsize(a.out) / 1e9:.3f} GB in {time.time() - t0:.1f}s, image id {cid[:12]}")
        if a.gzip_out > 0:
            gz_path = a.out + ".gz"
            t1 = time.time()
            _, gz_sz = gzip_file(a.out, gz_path, level=a.gzip_out)
            print(f"wrote {gz_path} {gz_sz / 1e9:.3f} GB in {time.time() - t1:.1f}s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
