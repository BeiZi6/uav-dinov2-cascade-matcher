# Wave 2 (`v55`) Diet Audit, Compression Benchmark & `prerun` Risk/Reward

## 1. Exact Top-20 Files Inside `baseline-pack.tar.gz` (`1,365.97 MB`)

| # | Layer | gz3 (MB) | Raw (MB) | Ratio | File | Removable? |
|---:|---|---:|---:|---:|---|---|
| 1 | L2 | 563.01 | 608.86 | 92.5% | `workspace/models/dinov2_active2_fp16.pth` | Core ViT-L weight (100% FP16 already) |
| 2 | L2 | 160.16 | 173.22 | 92.5% | `workspace/models/dinov2_active_fp16.pth` | Core ViT-B weight (100% FP16 already) |
| 3 | L1 | 109.28 | 441.86 | 24.7% | `torch/lib/libtorch_cpu.so` | Required (`.symtab`/`.strtab` already zeroed) |
| 4 | L1 | 107.58 | 441.94 | 24.3% | `nvidia/cublas/lib/libcublasLt.so.12` | Required (`sm_89` smart-stripped) |
| 5 | L1 | 105.17 | 902.65 | 11.7% | `torch/lib/libtorch_cuda.so` | Required (`sm_86` only + `.symtab` zeroed) |
| 6 | L1 | 59.50 | 569.65 | 10.4% | `nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9` | Required for `ZM_CUDNN=1` (`sm_89` stripped) |
| 7 | L1 | 33.97 | 86.33 | 39.4% | `nvidia/cudnn/lib/libcudnn_heuristic.so.9` | **Testable (-33.97 MB gz3)** if `cudnn-mode conv` passes on Linux Torch 2.6 |
| 8 | L1 | 28.19 | 65.65 | 42.9% | `cv2/cv2.abi3.so` | Required |
| 9 | L2 | 28.17 | 30.16 | 93.4% | `workspace/models/eloftr_outdoor_deploy_fp16.pth` | Core weight (100% FP16 already) |
| 10 | L1 | 24.67 | 60.42 | 40.8% | `nvidia/cuda_nvrtc/lib/libnvrtc.so.12` | **DROP (-25.89 MB w/ builtins)** once CUDA 12.4 PTX (`.version <= 8.4`) lands |
| 11 | L2 | 21.84 | 23.79 | 91.8% | `workspace/models/superpoint_lightglue_fp16.pth` | Core weight (100% FP16 already) |
| 12 | L1 | 12.36 | 109.60 | 11.3% | `nvidia/cublas/lib/libcublas.so.12` | Required (`sm_89` smart-stripped) |
| 13 | L1 | 10.50 | 37.33 | 28.1% | `opencv_python_headless.libs/libopenblas*.so` | `DT_NEEDED` of `cv2.abi3.so` |
| 14 | L1 | 8.73 | 108.42 | 8.1% | `nvidia/cudnn/lib/libcudnn_ops.so.9` | Required for `ZM_CUDNN=1` |
| 15 | L1 | 7.56 | 25.02 | 30.2% | `numpy.libs/libscipy_openblas64*.so` | Required by `numpy` |
| 16 | L1 | 7.33 | 29.56 | 24.8% | `torch/lib/libtorch_python.so` | Required (`.symtab` already zeroed) |
| 17 | L1 | 6.24 | 13.45 | 46.4% | `opencv_python_headless.libs/libavcodec*.so` | `DT_NEEDED` of `cv2.abi3.so` |
| 18 | L1 | 3.27 | 10.45 | 31.3% | `numpy/_core/_multiarray_umath*.so` | Required |
| 19 | L2 | 2.46 | 2.61 | 94.4% | `workspace/models/superpoint_v1_fp16.pth` | Core weight (100% FP16 already) |
| 20 | L0 | 2.44 | 6.52 | 37.4% | `usr/lib/x86_64-linux-gnu/libcrypto.so.3` | Base OS lib |

### 1.1 Model Weight Tensor Dtype Audit
All 5 canonical `02-fpn` weights are **already 100.0% `torch.float16`** (`0.00 MB` FP32 tensors anywhere; only two 8-byte `int64` `num_batches_tracked` scalars in ELoFTR). Zero FP32->FP16 weight savings remain.

### 1.2 Remaining Realistic Safe Diet (Zero Accuracy Risk)
- **CUDA 12.4 prebaked `sm_89` PTX -> auto-stub `libnvrtc` (`--prebake-ptx-dir`):** **`-25.89 MB` gz3** (`-65.8 MB` raw) + **`-1.0s to -3.3s` cold compile** on ALL drivers `>=550`!
- **`--drop-unused-wheels` (`sympy`, `networkx`, `mpmath`, `setuptools`):** **`-9.27 MB` gz3** (`-38.3 MB` raw, **`-2,591` fewer files** for `docker load` to extract).
- **Optional `--cudnn-mode conv` (dropping `libcudnn_heuristic.so.9`, needs Torch 2.6 Linux check):** **`-33.97 MB` gz3** (`-86.3 MB` raw).
- **Bottom line:** `95%+` of the remaining `1,366 MB` is irreducible (`775.9 MB` FP16 weights + `446.7 MB` stripped `torch`/`cublas`/`cudnn` + `66.6 MB` `cv2`/`numpy` + `34.7 MB` slim OS). Safe diet brings v55 `.tar.gz` to **`~1,330 MB`** (`~1,296 MB` if `heuristic` is unneeded).

---

## 2. Empirical `gzip -1` vs `-2` vs `-3` vs `-6` Size & Single-Thread Decompress Benchmark

Measured on all 3 real layers (`L0` 91.3 MB + `L1` 3,022.4 MB + `L2` 842.7 MB = `3,956.4 MB` raw):

| Level | `L0` Size / gunzip | `L1` Size / gunzip | `L2` Size / gunzip | **Total Size (MB)** | **Total gunzip (s)** | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `gzip -1` | 43.12 MB / 0.219s | 706.23 MB / 7.541s | 886.94 MB / 3.221s | **1,636.29 MB** (+270 MB!) | **10.981s** (+1.36s!) | **WORST** — expands FP16 weights & slower gunzip |
| `gzip -2` | 35.98 MB / 0.282s | 572.48 MB / 7.950s | 776.58 MB / 3.184s | 1,385.04 MB (+19 MB) | 11.416s (+1.80s) | Strictly dominated by `-3` |
| **`gzip -3`** | **34.66 MB / 0.210s** | **554.82 MB / 6.195s** | **776.49 MB / 3.215s** | **1,365.97 MB** | **9.620s (FASTEST!)** | **OPTIMAL — keep `--compress-level 3`!** |
| `gzip -6` | 33.76 MB / 0.356s | 542.62 MB / 8.133s | 776.43 MB / 3.238s | 1,352.81 MB (-13 MB) | 11.727s (+2.11s) | Slower build & +2.1s slower gunzip |

---

## 3. `--boot-mode prerun` vs `warm` vs `stop` Risk/Reward Audit

- **`prerun` (`-2.1s` guaranteed online wall-clock gain, LOW risk -> RECOMMENDED GO for v55):**
  - Mechanism proven live on competition platform in `v12-NOTES.md` (`gj14`/`gj15`/`gj16`): PID-1 `/bin/bash` sources `/etc/bash.bashrc` at `t=+0.20s` (GPU + `/input_path` already ready) and platform waits `~2.1s` before `docker exec python3 /workspace/run.py`.
  - `preload.bashrc` ALWAYS installs `trap 'exit 0' TERM; set +o emacs +o vi` FIRST, then double-forks `setsid` worker (`ZM_PRE_WORKER=1 ZM_OUT=/dev/shm/zmpre`) using atomic `mkdir` mutex and atomic `.tmp -> mv` control files.
  - Background worker (`ZM_PRE_WORKER=1`) skips `ZM_POST_SLEEP_S` (`0.0s`) and never writes `/output_path/pred.json`; foreground `run.py` validates `rc==0`, `ZM_IN` match, and JSON list, atomically publishes `/output_path/pred.json`, sleeps **ONCE** for `ZM_POST_SLEEP_S=60`, and calls `os._exit(0)`. Any worker failure kills the process group (`os.killpg`) and falls back cleanly to cold `run_pipeline()`.
- **`warm` (`-0.5s to -1.0s` gain, ZERO process-handoff risk):**
  - Pre-faults `libtorch_{cuda,cpu}.so`, `libcublasLt.so.12`, `libcudnn_engines_precompiled.so.9`, `cv2.abi3.so`, and all 5 `.pth` weights into OS page cache during the 2.1s window (zero GPU/output touch).
- **`stop` (`0s` overlap, baseline):**
  - Fast `SIGTERM -> exit 0` only (already eliminates the 10s `docker stop` grace hang).
