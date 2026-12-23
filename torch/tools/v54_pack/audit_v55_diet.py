"""Wave 2 Diet Audit: Top-30 compressed MB files in v54 tar.gz, 5-weight tensor dtypes,
and gzip level -1/-2/-3/-6 size vs single-threaded decompression speed benchmark.
"""
from __future__ import annotations

import collections
import gzip
import io
import json
import os
import sys
import tarfile
import time
import zipfile
import zlib

ARCHIVE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "references", "baseline-pack.tar.gz")


def inspect_archive_top30(path: str) -> dict:
    files: list[tuple[int, int, str, int]] = []  # (gz3_bytes, raw_bytes, path, layer_idx)
    dir_gz: collections.Counter[str] = collections.Counter()
    dir_raw: collections.Counter[str] = collections.Counter()
    layer_blobs: list[tuple[int, bytes]] = []

    with tarfile.open(path, "r:gz") as outer:
        man = json.load(outer.extractfile("manifest.json"))[0]
        for idx, lp in enumerate(man["Layers"]):
            raw_layer = outer.extractfile(lp).read()
            layer_blobs.append((idx, raw_layer))
            with tarfile.open(fileobj=io.BytesIO(raw_layer), mode="r:") as lt:
                for m in lt:
                    if not m.isfile():
                        continue
                    data = lt.extractfile(m).read()
                    # Exact gzip-3 size for files >= 256 KB, fast estimate for tiny files
                    if len(data) >= 262_144:
                        gz_sz = len(zlib.compress(data, 3))
                    else:
                        gz_sz = len(zlib.compress(data, 3))
                    files.append((gz_sz, len(data), m.name, idx))
                    parts = m.name.lstrip("./").split("/")
                    if "site-packages" in parts:
                        sp_i = parts.index("site-packages")
                        key = "site/" + "/".join(parts[sp_i + 1 : sp_i + 3])
                    else:
                        key = "/".join(parts[:2])
                    dir_gz[key] += gz_sz
                    dir_raw[key] += len(data)

    files.sort(reverse=True)
    print("=== TOP 30 LARGEST FILES BY COMPRESSED (gz3) MB ===", flush=True)
    for i, (gz, raw, nm, lidx) in enumerate(files[:30], 1):
        print(f"{i:2d}. L{lidx} gz3={gz/1e6:7.2f}MB  raw={raw/1e6:7.2f}MB  ({100*gz/max(1,raw):5.1f}%)  {nm}", flush=True)

    print("\n=== TOP 25 DIRECTORIES BY COMPRESSED (gz3) MB ===", flush=True)
    for k, gz in dir_gz.most_common(25):
        print(f"    gz3={gz/1e6:7.2f}MB  raw={dir_raw[k]/1e6:7.2f}MB  {k}", flush=True)

    # Benchmark gzip level -1 vs -2 vs -3 vs -6 compression size AND single-threaded gunzip speed
    # Use a representative combined stream: L0 (91 MB) + L1 (first 300 MB sample? No, benchmark full L0 + L1 + L2!)
    print("\n=== GZIP LEVEL -1 / -2 / -3 / -6: SIZE & SINGLE-THREAD DECOMPRESS SPEED ===", flush=True)
    # Test per layer so we see deps (highly compressible) vs app (FP16 weights) separately!
    for idx, blob in layer_blobs:
        label = ("L0_base", "L1_deps", "L2_app_weights")[idx]
        print(f"\n  Layer {label} (raw={len(blob)/1e6:.2f} MB):", flush=True)
        for lvl in (1, 2, 3, 6):
            t0 = time.perf_counter()
            comp = gzip.compress(blob, compresslevel=lvl)
            tc = time.perf_counter() - t0
            # Measure single-threaded gunzip (average of 2 runs on warm RAM)
            dtimes = []
            for _ in range(2):
                td0 = time.perf_counter()
                out = gzip.decompress(comp)
                dtimes.append(time.perf_counter() - td0)
                assert len(out) == len(blob)
            td = min(dtimes)
            mbps = (len(blob) / 1e6) / max(1e-6, td)
            print(
                f"    gzip -{lvl}: size={len(comp)/1e6:7.2f} MB | comp={tc:5.2f}s | "
                f"gunzip={td:5.3f}s ({mbps:6.1f} MB/s raw, {(len(comp)/1e6)/max(1e-6,td):5.1f} MB/s comp)",
                flush=True,
            )

    return {"n_files": len(files), "top30_gz3_mb": round(sum(x[0] for x in files[:30]) / 1e6, 2)}


if __name__ == "__main__":
    inspect_archive_top30(ARCHIVE)
