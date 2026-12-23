from __future__ import annotations

import gzip
import os
import re
import struct
import sys
import zipfile

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pack_torch as pt  # noqa: E402

CUDNN_WHL = os.path.join(ROOT, "assets", "wheels", "nvidia_cudnn_cu12-9.1.0.70-py3-none-manylinux2014_x86_64.whl")
TORCH_WHL = os.path.join(ROOT, "assets", "wheels", "torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl")


def elf_needed(data: bytes) -> list[str]:
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return []
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, _ = struct.unpack_from("<HHH", data, 58)
    secs = [struct.unpack_from("<IIQQQQI", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    needed: list[str] = []
    for _, sh_type, _, _, sh_offset, sh_size, sh_link in secs:
        if sh_type == 6:
            str_off = secs[sh_link][4]
            for pos in range(sh_offset, sh_offset + sh_size, 16):
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == 0:
                    break
                if d_tag == 1:
                    end = data.index(b"\x00", str_off + d_val)
                    needed.append(data[str_off + d_val : end].decode("utf-8", "replace"))
    return needed


def main() -> None:
    rows = []
    with zipfile.ZipFile(CUDNN_WHL) as z:
        for zi in sorted(z.infolist(), key=lambda x: -x.file_size):
            if ".so" not in zi.filename:
                continue
            d = z.read(zi)
            g_raw = len(gzip.compress(d, 3))
            d89, zfb = pt.strip_fatbin_target(d, 89)
            d89, zelf = pt.strip_elf_nonalloc(d89)
            g_89 = len(gzip.compress(d89, 3))
            kept = set()
            c80_only = 0
            for items in pt.fatbin_containers(d):
                a80s = [a for _, _, k, a in items if k == 2 and a in (80, 86, 89)]
                if a80s:
                    mx = max(a80s)
                    kept.add(mx)
                    if mx == 80:
                        c80_only += sum(sz for _, sz, k, a in items if k == 2 and a == 80)
            bn = zi.filename.rsplit("/", 1)[-1]
            needed = [n for n in elf_needed(d) if any(k in n for k in ("cudnn", "nvrtc", "cublas", "cuda", "nvJit"))]
            dlrefs = sorted(set(m.decode() for m in re.findall(rb"libcudnn_[a-z_]+\.so(?:\.9)?", d)))
            rows.append((bn, len(d), g_raw, g_89, zfb, zelf, sorted(kept), c80_only, needed, dlrefs))
            print(
                f"{bn:40s} raw={len(d)/1e6:6.2f}MB gz3={g_raw/1e6:6.2f}MB -> sm89_gz3={g_89/1e6:5.2f}MB "
                f"(fb_z={zfb/1e6:5.1f}MB elf_z={zelf/1e6:4.1f}MB kept={sorted(kept)} c80only={c80_only/1e6:.1f}MB)",
                flush=True,
            )
            print(f"    DT_NEEDED={needed}  dlopen_refs={dlrefs}", flush=True)

    tot_raw = sum(r[1] for r in rows)
    tot_gz = sum(r[2] for r in rows)
    tot_89 = sum(r[3] for r in rows)
    print(f"\nALL cuDNN .so: raw={tot_raw/1e6:.2f}MB gz3={tot_gz/1e6:.2f}MB -> sm89_gz3={tot_89/1e6:.2f}MB", flush=True)

    # Subsets
    conv_no_heur = {"libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_graph.so.9", "libcudnn_engines_precompiled.so.9"}
    conv_with_heur = conv_no_heur | {"libcudnn_heuristic.so.9"}
    conv_min_legacy = {"libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"}
    for label, s in (
        ("minimal_ops_cnn_only (no graph/engines/heur)", conv_min_legacy),
        ("conv_no_heuristic (ops+cnn+graph+precompiled)", conv_no_heur),
        ("conv_full_no_adv_no_rtc (ops+cnn+graph+precompiled+heur)", conv_with_heur),
    ):
        sr = sum(r[1] for r in rows if r[0] in s)
        sg = sum(r[2] for r in rows if r[0] in s)
        s89 = sum(r[3] for r in rows if r[0] in s)
        print(f"SUBSET {label:58s}: raw={sr/1e6:6.2f}MB gz3={sg/1e6:6.2f}MB -> sm89_gz3={s89/1e6:5.2f}MB", flush=True)

    # Check what libcudnn_* libraries libtorch_cuda.so references
    with zipfile.ZipFile(TORCH_WHL) as z:
        tc = z.read("torch/lib/libtorch_cuda.so")
    tc_refs = sorted(set(m.decode() for m in re.findall(rb"libcudnn[a-z_]*\.so(?:\.[0-9]+)?", tc)))
    print("\nlibtorch_cuda.so libcudnn refs:", tc_refs, flush=True)


if __name__ == "__main__":
    main()
