# Unit P-1: Layer-by-Layer Bloat Audit & Image Slimming (`v54-100x`)

## 1. Exact Breakdown of `02-fpn` (`1.395 GB` `.tar.gz` / `3.11 GB` `.tar`)

`02-fpn` was built on top of `an earlier base image` (`assets/slim.tar` + `assets/wheels/` with 8 ELF stubs in `assets/stubs/` + `KEEP_ARCHES={80,86,89}` + 5 active FP16 `.pth` weights + `v17/` + `stop.bashrc`), then wrapped with 3 additional `Dockerfile` layers (`COPY zmatch/`, `COPY run.py`, `ENV`), totaling **9 layers**:

| Component | `02-fpn` Raw (MB) | `02-fpn` gz3 (MB) | `v54` Safe Raw (MB) | `v54` Safe gz3 (MB) | `v54` Delta gz3 (MB) | Mechanism |
|---|---:|---:|---:|---:|---:|---|
| Base (`assets/slim.tar`, 4 -> 1 layer) | 129.67 | 45.60 | 90.83 | 34.63 | **-10.97** | Merge L0..L3, drop apt/dpkg/cache (8.74 MB), perl (7.64 MB), pip (7.13 MB), unused stdlib/include (7.11 MB), apt bins (4.76 MB), docs/man/locale (1.03 MB) |
| `torch/lib/libtorch_cuda.so` | 902.65 | 198.07 | 902.65 | 105.17 | **-92.90** | Per-container smart `--target-arch 89` (`sm_80` dropped where `sm_86` exists: -123.41 MB SASS) + non-ALLOC `.symtab`/`.strtab` zeroed (-25.44 MB) |
| `torch/lib/libtorch_cpu.so` | 441.86 | 121.63 | 441.86 | 109.28 | **-12.35** | Non-ALLOC `.symtab` (12.71 MB) + `.strtab` (76.74 MB) verified outside all `PT_LOAD` segments |
| `torch/lib/libtorch_python.so` | 29.56 | 8.53 | 29.56 | 7.33 | **-1.20** | Non-ALLOC `.symtab`/`.strtab` zeroed (-7.46 MB) |
| `nvidia/cublas/lib/libcublasLt.so.12` | 441.94 | 117.00 | 441.94 | 107.58 | **-9.42** | Smart `--target-arch 89` (-14.16 MB `sm_80` where `sm_86`/`sm_89` exists; preserves 11.84 MB `sm_80`-only + 6.74 MB `sm_89`) |
| `nvidia/cublas/lib/libcublas.so.12` | 109.60 | 17.90 | 109.60 | 12.36 | **-5.54** | Smart `--target-arch 89` (-7.79 MB `sm_80` where `sm_86` exists; preserves 3.58 MB `sm_80`-only) |
| Other deps files (safe drops) | 292.02 | 90.09 | 254.27 | 80.74 | **-9.35** | Drop `torch/bin/protoc*` (10.66 MB), `torch/_inductor/` (4.89 MB), `torch/testing/_internal/` (4.56 MB), `torch/onnx/` (1.53 MB), `numpy/*/tests/`, `numpy/{testing,f2py,doc}/`, `RECORD`, `nvidia/*/include/` (-1,066 files) |
| Optional unused wheels (`sympy`, `networkx`, `mpmath`, `setuptools`) | (incl. above) | (incl. above) | -38.27 | -9.27 | **-9.27** | Not imported at `import torch` or `v17` runtime (-2,591 files; opt-in via `--drop-wheel`) |
| 5 active FP16 `.pth` weights | 838.63 | 775.64 | 838.63 | 775.64 | 0.00 | Exact bit-identical weights (see §4 hash alert) |
| **Total (`.tar.gz`, gz3)** | **3,185.9** | **~1,395** | **~3,071** | **~1,223** | **-172 MB** | **-12.3% compressed**, **-3,657 files**, **9 -> 3 layers** |
| **Total (`hybrid` uncompressed `.tar`)** | — | — | **~1,286 MB** | **(447 MB gz + 839 MB raw)** | **-109 MB vs 02 `.tar.gz`, -68% gunzip!** | Gzip-3 `base` + `deps` blobs, **raw uncompressed** `app` blob (zero gunzip on 839 MB weights during `docker load`) |

---

## 2. Critical Finding: Why Naive `--keep-arch 89` Breaks PyTorch 2.6.0 + cuBLAS 12.4

Measured via `tools/fatbin_stat.py` and per-container inspection across all 25 wheels in `assets/wheels/`:

| Library | Total Fatbin | Present SASS Arches | `sm_89` Present? | `sm_80`-Only Containers (no `sm_86`/`sm_89`) | `sm_80` Redundant on `sm_89` |
|---|---:|---|---|---:|---:|
| `torch/lib/libtorch_cuda.so` | 789.8 MB | `50, 60, 70, 75, 80, 86, 90` | **NO (0.0 MB!)** | 0.00 MB (all 341 containers have `sm_86`) | **123.41 MB** |
| `nvidia/cublas/lib/libcublas.so.12` | 94.7 MB | `50, 60, 61, 70, 75, 80, 86, 90` | **NO (0.0 MB!)** | **3.58 MB** (75 containers) | **7.79 MB** |
| `nvidia/cublas/lib/libcublasLt.so.12` | 280.4 MB | `50, 60, 61, 70, 75, 80, 86, 89, 90` | **Partial (6.74 MB)** | **11.84 MB** (125 containers) | **14.16 MB** |

- **Verdict:** Naive `--keep-arch 89` zeroes 100% of `libtorch_cuda.so` and `libcublas.so.12`, causing immediate `CUDA error: no kernel image is available for execution on the device` on RTX 4090 (`sm_89`).
- **Solution implemented in `tools/pack_torch.py --target-arch 89`:** For each fatbin container independently, keep **only the single highest binary-compatible SASS cubin `<= 89` in `{80, 86, 89}`** (so every `libtorch_cuda.so` container keeps `sm_86`, every `libcublas` container keeps `sm_86` or `sm_80`-fallback, and every `libcublasLt` container keeps `sm_89` else `sm_86` else `sm_80`). This saves **145.36 MB** of SASS cubins (**-104.16 MB** in `.tar.gz`) with **100% identical kernel selection** on RTX 4090.

---

## 3. Safe vs Unsafe Dependency Stripping Audit

- **ELF `DT_NEEDED` check:**
  - `cv2/cv2.abi3.so` directly links `libavcodec`, `libavformat`, `libavutil`, `libswscale`, `libopenblas`, `libpng16` -> keep `opencv_python_headless.libs/` (drop only `cv2/data/` 9.76 MB).
  - `torch/lib/libtorch_cuda.so` + `libtorch_cpu.so` link `libnccl`, `libcusparse`, `libcusparseLt`, `libcurand`, `libcufft`, `libcupti` (plus `libnvrtc`, `libnvJitLink`) -> replaced by the 8 verified 14–30 KB stubs in `assets/stubs/` (saves **1,168.1 MB** raw).
  - `libtorch_cpu.so` + `libtorch_cuda.so` + `libtorch_python.so` contain **122.35 MB** of unstripped non-ALLOC (`SHF_ALLOC=0`, `sh_addr=0`) `.symtab` + `.strtab` sitting in a gap between `PT_LOAD` segments (`in_PT_LOAD=False`). Zeroing them in-place saves **~17.2 MB** `.tar.gz` with zero change to any `PT_LOAD` segment, virtual address, or dynamic symbol table.
- **Python `import torch` dependency check:**
  - **MUST KEEP** (imported eagerly by `import torch`): `torch/distributed/`, `torch/ao/`, `torch/export/`, `torch/_export/`, `torch/testing/__init__.py`, `torchgen/`, `typing_extensions`.
  - **SAFE TO DROP** (never imported by `import torch` or `v17`): `torch/bin/protoc*` (10.66 MB), `torch/_inductor/` (4.89 MB), `torch/testing/_internal/` (4.56 MB), `torch/onnx/` (1.53 MB), `torch/{include,share,test}/`, `caffe2/`, `numpy/{*/tests,testing,f2py,doc}/`, `nvidia/*/include/`, `*.pyi`, `*.a`, `__pycache__`, `RECORD`.

---

## 4. Archive Compression & Weight Storage Tradeoffs

### 4.1 Measured Compression on the 5 Active FP16 `.pth` Weights (`838.63 MB`)

| File | Raw (MB) | `gzip -1` (MB) | `gzip -3` (MB) | `gzip -6` (MB) | ZIP Format |
|---|---:|---:|---:|---:|---|
| `dinov2_active_fp16.pth` | 173.22 | 182.96 (+5.6%!) | 160.16 (6.8s) | 160.16 (15.7s) | 182 STORED, 18.2 KB pkl |
| `dinov2_active2_fp16.pth` | 608.85 | 643.17 (+5.6%!) | 563.00 (35.7s) | 563.00 (37.6s) | 350 STORED, 36.4 KB pkl |
| `eloftr_outdoor_deploy_fp16.pth` | 30.16 | 31.77 | 28.17 | 28.17 | 153 STORED, 17.7 KB pkl |
| `superpoint_lightglue_fp16.pth` | 23.79 | 25.07 | 21.84 | 21.84 | 266 STORED, 28.5 KB pkl |
| `superpoint_v1_fp16.pth` | 2.61 | 2.73 | 2.46 | 2.46 | 30 STORED, 2.0 KB pkl |
| **Total** | **838.63** | **885.70 (+47.1 MB)** | **775.64 (-63.0 MB)** | **775.64 (-63.0 MB)** | **All uncompressed ZIP_STORED** |

- **NEVER use `gzip -1`** on FP16 weights: it **expands** them by `+47.1 MB` while still paying `gunzip` CPU!
- **`gzip -6` vs `gzip -3`**: **0.00 MB** smaller on weights, 2× slower compression. Always use **`gzip -3`**.
- **Optimal `docker load` format — Hybrid Uncompressed `.tar` (`--layer-format hybrid`)**:
  - Verified via `slim.tar` that Docker `manifest.json` `Layers` supports per-layer gzipped blobs mixed with uncompressed blobs (with `rootfs.diff_ids` storing uncompressed tar SHA-256).
  - Putting `base.tar.gz` (34.6 MB) + `deps.tar.gz` (~412 MB) + **uncompressed `app.tar`** (839.4 MB) inside an uncompressed `.tar` yields **`~1.286 GB`** (still **-109 MB smaller** than `02-fpn`'s `1.395 GB` `.tar.gz`!) while eliminating **68%** of single-threaded `gunzip` CPU during `docker load` (zero decompression on 839 MB of weights; saves ~2.5–4.0s on load floor).
- **Weight storage formats (`safetensors` / mmap / FP8 / INT8 / byte-shuffle):**
  - `.pth` files are already `ZIP_STORED` (uncompressed contiguous raw FP16 buffers + 2–36 KB pickle metadata) and `backbone.py` already loads via `torch.device("meta")` + `map_location=cuda` + `assign=True`. Converting to `safetensors` saves <100 KB and adds a wheel dependency.
  - **FP8/INT8 storage with FP16 unpack is LOSSY** (3-bit E4M3 mantissa vs 10-bit FP16 perturbs DINOv2 cosine margins & matcher descriptors -> unacceptable risk to `1.0000` / `<0.25 px` gate).
  - **Lossless FP16 byte-plane shuffle** (measured on `dinov2_active_fp16.pth`): exact bit-for-bit lossless, saves `7.8%` (`160.14 -> 147.70 MB`, ~60 MB total), not worth adding runtime unshuffle latency & editing `v17/zmatch/backbone.py`.

### 4.2 CRITICAL WEIGHT HASH ALERT (`v17/models/` vs `02-fpn` Online `1.0000`)

- `v17/models/dinov2_active_fp16.pth` (`ade1217ca5ffbccc`, 173,221,873 B) and `dinov2_active2_fp16.pth` (`44a13a665f27845a`, 608,854,063 B) **DIFFER in 68 and 100 tensors** from the online `v49-apex`/`02-fpn` `1.0000` checkpoints (`c73bd8d924c63e80`, 173,222,237 B and `acaac0e4a9074ef9`, 608,855,463 B)!
- The exact `02-fpn` checkpoints are preserved intact inside `assets/parts/l4full.partaa..partay` (while `eloftr`, `lightglue`, `superpoint` in `v17/models/` match `664e013ac3a48d6b`, `217824d953956a25`, `30b50911849580b9` exactly).
- Unit P-3 release builder will strictly verify all 5 canonical `02-fpn` SHA-256 hashes before emitting any archive.

---

## 5. `time.sleep(60)` Removal & `stop.bashrc` Verification

- `v17/run.py`: verified zero `time.sleep(60)` calls; `tools/pack_torch.py` now enforces a hard error if `/workspace/run.py` contains `time.sleep(60)` (unless `--allow-sleep`).
- `v16/min/stop.bashrc`: verified LF-only (899 B), exact `if [ "$$" = 1 ]; then trap 'exit 0' TERM; set +o emacs +o vi; fi`; wired directly into `tools/pack_torch.py --bashrc` and `tools/pack_v17.sh`.
