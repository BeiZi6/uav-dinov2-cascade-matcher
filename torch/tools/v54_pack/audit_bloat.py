from __future__ import annotations

import collections
import gzip
import hashlib
import io
import json
import os
import re
import struct
import sys
import tarfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from fatbin_stat import entries  # noqa: E402

SLIM_TAR = os.path.join(ROOT, "assets", "slim.tar")
WHEELS_DIR = os.path.join(ROOT, "assets", "wheels")
STUBS_DIR = os.path.join(ROOT, "assets", "stubs")
MODELS_DIR = os.path.join(ROOT, "v17", "models")

STUB_MAP = {
    "nvidia/nccl/lib/libnccl.so.2": "libnccl.so.2",
    "nvidia/cusparse/lib/libcusparse.so.12": "libcusparse.so.12",
    "cusparselt/lib/libcusparseLt.so.0": "libcusparseLt.so.0",
    "nvidia/curand/lib/libcurand.so.10": "libcurand.so.10",
    "nvidia/cufft/lib/libcufft.so.11": "libcufft.so.11",
    "nvidia/cuda_nvrtc/lib/libnvrtc.so.12": "libnvrtc.so.12",
    "nvidia/nvjitlink/lib/libnvJitLink.so.12": "libnvJitLink.so.12",
    "nvidia/cuda_cupti/lib/libcupti.so.12": "libcupti.so.12",
}

MAGIC = 0xBA55ED50


def fatbin_containers(data: bytes):
    pos = 0
    magic_b = struct.pack("<I", MAGIC)
    while True:
        k = data.find(magic_b, pos)
        if k < 0:
            return
        ver, hsz, fsz = struct.unpack_from("<HHQ", data, k + 4)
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


def strip_fatbin_smart(data: bytes, target_sm: int = 89, compat_arches=(80, 86, 89)) -> tuple[bytes, int]:
    """Per-container smart strip: keep ONLY the highest compatible cubin <= target_sm."""
    b = bytearray(data)
    zeroed = 0
    allowed = tuple(sorted(a for a in compat_arches if a <= target_sm))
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


def strip_elf_nonalloc(data: bytes) -> tuple[bytes, int]:
    """Zero non-ALLOC ELF .symtab/.strtab/.debug* sections that have zero overlap with any PT_LOAD segment."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return data, 0
    e_phoff, e_shoff = struct.unpack_from("<QQ", data, 32)
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", data, 54)
    if not e_shoff or not e_shnum or e_shstrndx >= e_shnum:
        return data, 0
    loads: list[tuple[int, int]] = []
    for i in range(e_phnum):
        p_type, _p_flags, p_offset, _v, _p, p_filesz = struct.unpack_from(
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


def audit_slim() -> dict:
    info = {"layers": [], "removable_categories_mb": {}, "base_raw_mb": 0.0, "base_gz_mb": 0.0, "slimmed_raw_mb": 0.0, "slimmed_gz3_mb": 0.0}
    cats = collections.Counter()
    slim_buf = io.BytesIO()
    with tarfile.open(SLIM_TAR, "r") as s:
        man = json.load(s.extractfile("manifest.json"))[0]
        cfg = json.load(s.extractfile(man["Config"]))
        with tarfile.open(fileobj=slim_buf, mode="w", format=tarfile.PAX_FORMAT) as out_t:
            seen_names = set()
            for i, lp in enumerate(man["Layers"]):
                b = s.extractfile(lp).read()
                is_gz = b[:2] == b"\x1f\x8b"
                raw = gzip.decompress(b) if is_gz else b
                info["base_raw_mb"] += len(raw) / 1e6
                info["base_gz_mb"] += len(b) / 1e6
                n_files = 0
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as lt:
                    for m in lt:
                        p = m.name.lstrip("./")
                        drop = False
                        if m.isfile():
                            n_files += 1
                            if p.startswith(("usr/share/doc/", "usr/share/man/", "usr/share/locale/", "usr/share/info/")):
                                cats["docs_man_locale"] += m.size; drop = True
                            elif p.startswith(("var/lib/apt/", "var/cache/", "var/lib/dpkg/", "var/log/")):
                                cats["apt_dpkg_cache"] += m.size; drop = True
                            elif any(x in p for x in (
                                "python3.11/ensurepip", "python3.11/test", "python3.11/idlelib",
                                "python3.11/pydoc_data", "python3.11/lib2to3", "python3.11/tkinter",
                                "python3.11/turtledemo", "python3.11/config-3.11", "usr/local/include/",
                            )):
                                cats["python_unused_stdlib_inc"] += m.size; drop = True
                            elif p.startswith("usr/local/lib/python3.11/site-packages/pip"):
                                cats["pip"] += m.size; drop = True
                            elif p.startswith(("usr/lib/x86_64-linux-gnu/perl", "usr/share/perl", "usr/bin/perl")):
                                cats["perl"] += m.size; drop = True
                            elif p.startswith(("usr/bin/apt", "usr/lib/apt", "usr/lib/x86_64-linux-gnu/libapt")):
                                cats["apt_bins"] += m.size; drop = True
                            else:
                                cats["core_kept"] += m.size
                        if not drop and m.isfile() and p not in seen_names:
                            seen_names.add(p)
                            out_t.addfile(m, lt.extractfile(m))
                info["layers"].append({
                    "idx": i, "is_gz": is_gz, "blob_mb": round(len(b) / 1e6, 2),
                    "raw_mb": round(len(raw) / 1e6, 2),
                    "diff_id_matches_raw": cfg["rootfs"]["diff_ids"][i] == f"sha256:{hashlib.sha256(raw).hexdigest()}",
                    "files": n_files,
                })
    slim_raw = slim_buf.getvalue()
    info["base_raw_mb"] = round(info["base_raw_mb"], 2)
    info["base_gz_mb"] = round(info["base_gz_mb"], 2)
    info["slimmed_raw_mb"] = round(len(slim_raw) / 1e6, 2)
    info["slimmed_gz3_mb"] = round(len(gzip.compress(slim_raw, 3)) / 1e6, 2)
    info["removable_categories_mb"] = {k: round(v / 1e6, 2) for k, v in cats.most_common()}
    return info


def audit_deps_fast() -> dict:
    """Measure exact v49 vs v54_safe vs v54_no_unused_wheels using gzip-1/3 on modified .so files (cached)."""
    v49_drops = [re.compile(p) for p in (
        r"^nvidia/cudnn/lib/libcudnn_", r"^nvidia/cudnn/include/", r"^nvidia/cusolver/",
        r"^torch/lib/libtorch_cuda_linalg\.so", r"^nvidia/cuda_nvrtc/lib/libnvrtc-builtins",
        r"^nvidia/cuda_cupti/lib/lib(nvperf|checkpoint|pcsampling)", r"^cv2/data/",
        r"^torch/include/", r"\.pyi$", r"\.a$", r"^torch/share/",
    )]
    v54_extra_drops = [re.compile(p) for p in (
        r"^torch/bin/protoc", r"^torch/testing/_internal/", r"^torch/test/",
        r"^torch/_inductor/", r"^torch/onnx/", r"^caffe2/",
        r"^numpy/(.*/)?tests/", r"^numpy/testing/", r"^numpy/f2py/", r"^numpy/doc/",
        r"^nvidia/[^/]+/include/", r"__pycache__", r"\.pyc$",
        r"^torch-2\.6\.0\.dist-info/RECORD$",
    )]
    unused_wheel_prefixes = ("sympy-", "networkx-", "mpmath-", "setuptools-")

    # 1. Measure exact gzip-3 on the big .so files once (v49 vs v54 smart-89 + elf-strip)
    so_targets = [
        ("torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl", "torch/lib/libtorch_cuda.so"),
        ("torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl", "torch/lib/libtorch_cpu.so"),
        ("torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl", "torch/lib/libtorch_python.so"),
        ("nvidia_cublas_cu12-12.4.5.8-py3-none-manylinux2014_x86_64.whl", "nvidia/cublas/lib/libcublasLt.so.12"),
        ("nvidia_cublas_cu12-12.4.5.8-py3-none-manylinux2014_x86_64.whl", "nvidia/cublas/lib/libcublas.so.12"),
    ]
    so_deltas = {}
    tot_v49_so_gz3 = 0
    tot_v54_so_gz3 = 0
    tot_fatbin_extra = 0
    tot_elf_strip = 0
    for whl, mem in so_targets:
        with zipfile.ZipFile(os.path.join(WHEELS_DIR, whl)) as z:
            raw = z.read(mem)
        # v49: keep 80,86,89
        b49 = bytearray(raw)
        z49 = 0
        for off, sz, kind, arch in entries(raw):
            if (kind == 2 and arch not in (80, 86, 89)) or (kind == 1 and arch > 89):
                b49[off : off + sz] = bytes(sz)
                z49 += sz
        g49 = len(gzip.compress(bytes(b49), 3))
        # v54: smart target 89 + elf nonalloc strip
        d54, z54 = strip_fatbin_smart(raw, target_sm=89)
        d54, e54 = strip_elf_nonalloc(d54)
        g54 = len(gzip.compress(d54, 3))
        tot_v49_so_gz3 += g49
        tot_v54_so_gz3 += g54
        tot_fatbin_extra += (z54 - z49)
        tot_elf_strip += e54
        so_deltas[mem] = {
            "raw_mb": round(len(raw) / 1e6, 2),
            "v49_zeroed_mb": round(z49 / 1e6, 2),
            "v49_gz3_mb": round(g49 / 1e6, 2),
            "v54_fatbin_zeroed_mb": round(z54 / 1e6, 2),
            "v54_elf_zeroed_mb": round(e54 / 1e6, 2),
            "v54_gz3_mb": round(g54 / 1e6, 2),
            "gz3_saved_mb": round((g49 - g54) / 1e6, 2),
        }
        print(f"  SO {mem}: v49_gz3={g49/1e6:.2f}MB -> v54_gz3={g54/1e6:.2f}MB (saved {(g49-g54)/1e6:.2f}MB; +fatbin={(z54-z49)/1e6:.1f}MB, elf={e54/1e6:.1f}MB)", flush=True)

    # 2. Measure exact compressed/raw totals for all other files across all wheels
    other_v49_raw = other_v49_whl_comp = 0
    other_v54_raw = other_v54_whl_comp = 0
    other_v54_nowhl_raw = other_v54_nowhl_whl_comp = 0
    so_set = {m for _, m in so_targets}
    files_v49 = files_v54 = files_v54_nowhl = 0
    for w in sorted(os.listdir(WHEELS_DIR)):
        if not w.endswith(".whl") or w.startswith("nvidia_cusolver_cu12"):
            continue
        is_unused_w = w.startswith(unused_wheel_prefixes)
        with zipfile.ZipFile(os.path.join(WHEELS_DIR, w)) as z:
            for zi in z.infolist():
                if zi.is_dir():
                    continue
                name = zi.filename
                m = re.match(r"[^/]+\.data/(purelib|platlib|scripts|headers|data)/(.*)", name)
                if m:
                    if m[1] not in ("purelib", "platlib"):
                        continue
                    name = m[2]
                if any(p.search(name) for p in v49_drops):
                    continue
                if name in so_set:
                    files_v49 += 1; files_v54 += 1; files_v54_nowhl += 1
                    continue
                if name in STUB_MAP:
                    sz = os.path.getsize(os.path.join(STUBS_DIR, STUB_MAP[name]))
                    csz = sz // 2
                else:
                    sz = zi.file_size
                    csz = zi.compress_size
                files_v49 += 1
                other_v49_raw += sz; other_v49_whl_comp += csz
                if any(p.search(name) for p in v54_extra_drops):
                    continue
                files_v54 += 1
                other_v54_raw += sz; other_v54_whl_comp += csz
                if not is_unused_w:
                    files_v54_nowhl += 1
                    other_v54_nowhl_raw += sz; other_v54_nowhl_whl_comp += csz

    so_raw_sum = sum(v["raw_mb"] for v in so_deltas.values())
    return {
        "so_breakdown": so_deltas,
        "summary": {
            "v49_deps_files": files_v49,
            "v49_deps_raw_mb": round(so_raw_sum + other_v49_raw / 1e6, 2),
            "v49_deps_gz3_est_mb": round((tot_v49_so_gz3 + other_v49_whl_comp) / 1e6, 2),
            "v54_safe_deps_files": files_v54,
            "v54_safe_deps_raw_mb": round(so_raw_sum + other_v54_raw / 1e6, 2),
            "v54_safe_deps_gz3_est_mb": round((tot_v54_so_gz3 + other_v54_whl_comp) / 1e6, 2),
            "v54_slim_wheels_files": files_v54_nowhl,
            "v54_slim_wheels_raw_mb": round(so_raw_sum + other_v54_nowhl_raw / 1e6, 2),
            "v54_slim_wheels_gz3_est_mb": round((tot_v54_so_gz3 + other_v54_nowhl_whl_comp) / 1e6, 2),
            "extra_fatbin_zeroed_mb": round(tot_fatbin_extra / 1e6, 2),
            "elf_symtab_zeroed_mb": round(tot_elf_strip / 1e6, 2),
            "so_gz3_saved_mb": round((tot_v49_so_gz3 - tot_v54_so_gz3) / 1e6, 2),
            "extra_file_drops_raw_mb": round((other_v49_raw - other_v54_raw) / 1e6, 2),
            "extra_file_drops_gz_mb": round((other_v49_whl_comp - other_v54_whl_comp) / 1e6, 2),
            "unused_wheels_raw_mb": round((other_v54_raw - other_v54_nowhl_raw) / 1e6, 2),
            "unused_wheels_gz_mb": round((other_v54_whl_comp - other_v54_nowhl_whl_comp) / 1e6, 2),
        },
    }


def main() -> None:
    print("=== 1. SLIM.TAR AUDIT ===", flush=True)
    slim_res = audit_slim()
    print(json.dumps(slim_res, indent=2), flush=True)
    print("\n=== 2. DEPS LAYER AUDIT (v49 vs v54) ===", flush=True)
    deps_res = audit_deps_fast()
    print(json.dumps(deps_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
