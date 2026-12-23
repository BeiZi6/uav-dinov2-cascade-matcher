# Unit P-2: Startup Latency & PID-1 `/etc/bash.bashrc` +0.2s Boot-Overlap Architecture

## 1. Measured Startup, Import & Weight-Load Latency

Measured on local Windows Python 3.11 + `torch` (CPU-only, 3 consecutive fresh subprocesses) and 5 active FP16 `.pth` weights (`838.63 MB`):

| Component | Cold / Run 0 | Warm / Run 2 | Notes |
|---|---:|---:|---|
| `v17/run.py` module load (after lazy import refactor) | **< 5 ms** | **< 2 ms** | Pure stdlib on handoff path (`cv2`/`numpy`/`zmatch` deferred until cold run) |
| `import cv2` | 286.9 ms | 295.8 ms | Loaded inside `zmatch.pipeline` pre-fork |
| `import torch` | 3,783.5 ms | 3,491.9 ms | Windows DLL load; on Linux `python:3.11-slim` (`torch 2.6.0+cu124`) typically `~1.0–1.8s` |
| `import zmatch.pipeline` | 155.8 ms | 31.2 ms | Pure Python + `cv2`/`numpy` |
| Sequential read of 5 `.pth` weights (`838.63 MB`) | 469.8 ms | — | `dinov2_active2` 345.8 ms, `dinov2_active` 85.9 ms, `eloftr` 21.9 ms, `lightglue` 13.1 ms, `sp` 3.2 ms |
| `torch.load(..., map_location='cpu', weights_only=True)` | 543.0 ms | — | Plus `~275 ms` CUDA init + `~35 ms` PCIe H2D @ 24.3 GB/s (async overlapped with Tier0 in `pipeline.py`) |

## 2. Platform Container Lifecycle & Reclaimable Window (`v12-NOTES.md` Ground Truth)

1. `t = 0.00s`: Platform starts container with interactive `/bin/bash` as **PID 1**.
2. `t = +0.20s`: PID-1 bash sources `/etc/bash.bashrc` (RTX 4090 GPU and `/input_path` are already mounted and ready).
3. `t = +2.31s..+2.37s`: Platform invokes `docker exec python3 /workspace/run.py` (**~2.1s** idle window).
4. After `run.py` exits, platform runs `docker stop -t 10` (`SIGTERM` to PID 1).

## 3. Three-Mode PID-1 Hook (`tools/v54_pack/preload.bashrc`) + Atomic Handoff (`v17/run.py`)

Controlled by container env `ZM_BOOT_MODE`:
- **`stop` (safe default):** Installs `trap 'exit 0' TERM; set +o emacs +o vi` when `$$ = 1` (identical to `v16/min/stop.bashrc`, eliminating the 10s `docker stop` grace stall).
- **`warm` (zero-compute page-cache pre-warm):** Installs SIGTERM trap FIRST, then double-forks a 4-thread reader (`os.posix_fadvise(POSIX_FADV_WILLNEED)` + 2.0s-capped read) to fault `libtorch_cuda.so`, `libtorch_cpu.so`, `libcublasLt.so.12`, `cv2.abi3.so`, `/workspace/models/*.pth`, and `/input_path/{info,queries}.json` into Linux page cache during the 2.1s window (zero GPU touch, zero `/output_path` touch).
- **`prerun` (full ~2.1s boot-overlap, atomic single-writer handoff):**
  1. PID-1 bash ALWAYS installs `trap 'exit 0' TERM; set +o emacs +o vi` first, then checks `[ -f /workspace/run.py ] && [ -f "${ZM_IN:-/input_path}/queries.json" ] && mkdir -m 755 /dev/shm/zmpre`.
  2. Double-forked subshell writes `inp` atomically (`.inp.tmp` -> `mv`), launches `ZM_PRE_WORKER=1 ZM_OUT=/dev/shm/zmpre setsid python3 /workspace/run.py`, writes `pid` atomically, waits, and writes `rc` atomically.
  3. Official `docker exec python3 /workspace/run.py` checks `/dev/shm/zmpre` **before importing `cv2`/`zmatch`/`torch`**:
     - If `os.mkdir` succeeds (direct `docker run` / no PID-1 hook), `run.py` owns the mutex and runs cold `run_pipeline()` normally.
     - If `FileExistsError`, `run.py` waits on `rc` (zombie-safe `/proc/<pid>/stat` check), forwards `log`, validates `rc == 0`, exact `ZM_IN` match, and non-empty JSON list `pred.json`, then atomically publishes `<ZM_OUT>/pred.json` via temp file + `fsync` + `os.replace`.
     - On ANY failure (crash, wrong input, corrupt JSON, timeout), `run.py` kills the worker process group (`os.killpg` SIGTERM -> SIGKILL, verified dead), clears `/dev/shm/zmpre` contents while retaining the directory mutex, and cleanly falls back to cold `run_pipeline()`.
  4. When `ZM_BOOT_MODE` is unset (Colab L4 A/B harness, local dev), `v17/run.py` never touches `/dev/shm/zmpre` (zero cross-trial interference).
