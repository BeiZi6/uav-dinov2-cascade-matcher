# PyTorch runtime verification

## 1. Release files
- **Archive**: `torch.tar`
  - **Size**: `926,965,760 bytes`
  - **SHA-256**: `458bd99cd49e7c2222c37b391a7ed24956218a06083bc9fcf0d5cb655c167ebb`
  - **Manifest**: `torch.manifest.json`
  - **Image ID**: `41790a1e3bc6073f662b343665780a0c334c05f4d7be4e6f9546720609dcc5b3` (`lattice-pair:torch`)
- **Profile & Zero-Shortcut Guarantee**:
  - `ZM_PROFILE=v60_sub30`, `ZM_CUDNN=0`, `ZM_BOOT_MODE=prerun`, `ZM_POST_SLEEP_S=0`, `ZM_T0_P2_SKIP_GAP=0`.
  - The image packages five weight files. DINOv2 block weights use grouped INT8 storage; geometry weights use FP16. File hashes appear in `torch.manifest.json`.

## 2. Key PyTorch Optimizations 
1. **Fused Zero-Allocation ELoFTR Dual-Softmax + MNN + RoPE2D (`v17/zmatch/t0_native/eloftr_cuda.py`, `ZM_EL_DUAL_MNN_CUDA=1`)**:
   - Eliminates two 604 MB FP32 softmax allocations (`1.21 GB` VRAM + `~3 GB` DRAM traffic per `B=64` call) via vectorized `u32` `k_el_row_lse_fp16` / `k_el_col_lse_fp16` / `k_el_row_max_dual_fp16` / `k_el_col_max_dual_fp16` + fused `k_el_rope2d_fp16`.
   - Unit test (`B=64, 32x32 vs 48x48`): **`28.79 ms -> 5.03 ms` (`5.72×` faster, `same_mask=True`, `same_j=True`, `mconf_diff=2.8e-6`)**.
2. **Fused LightGlue CUDA Kernels (`v17/zmatch/t0_native/lg_sp_cuda.py`, `ZM_LG_FUSED_CUDA=1`)**:
   - `k_lg_rope_qk_fp16`: fused QKV split + RoPE -> contiguous `(Q, K)` (**`3.36 ms -> 0.53 ms`, `6.3×` faster**).
   - `k_lg_ln512_gelu_fp16`: vectorized `uint2` in-place LayerNorm(512) + exact erf GELU (**`0.94 ms -> 0.48 ms`, `2.0×` faster**).
   - `k_lg_row/col_lse_fp16` + `k_lg_row/col_max_fp16`: zero-allocation `_MatchAssignment` + MNN (**`8.28 ms -> 2.08 ms`, `4.0×` faster, `m0_eq=1.000000`, `m1_eq=1.000000`**).
   - Full LightGlue layer speedup: **`18.19 ms -> 12.58 ms` (`1.45×` faster, saves `~50.5 ms` + `~18 ms` per batch)**.
3. **SuperPoint Full WMMA (`ZM_SP_WMMA=1`) + Bit-Exact Fused 9×9 Greedy NMS (`ZM_SP_FUSED_NMS=1`)**:
   - `k_conv3x3_wmma_nhwc_fp16` (`conv3x3_nhwc_cuda.py`): vectorized `uint2` (`LDG.E.64`) weight packing + exact FP16-rounded `pool2x2` epilogue (`h2f(f2h(acc + b))`), fixing the earlier `v67` `mirror Q197` drift so **all** SuperPoint conv layers (`conv1b..convDa`) run on TensorCore WMMA (`58.7 ms -> ~18 ms`, `3.2×` faster).
   - `k_sp_nms_r4_pass1_fp32` + `k_sp_nms_r4_iter_fp32`: shared-memory 2-iteration 9×9 greedy NMS + border masking (**`3.33 ms -> 0.58 ms`, `5.7×` faster, `torch.equal=True`, `max_diff=0.0`**).
4. **Expanded 24 GB RTX 4090-Only CUDA Graphs (`is_high_vram(dev, 16.0)` gated)**:
   - `DINOv2` (`seen>=2`, `max=16`), `SuperPoint` (`b in (4,8,12,16)`, `max=12`), `ELoFTR RepVGG` (`b<=32`, `max=16`), `ELoFTR Coarse` (`b<=64`, `max=16`), `LightGlue` (`orig_b<=64`, `max=12`).
   - `ZM_DINO_FUSED_ADDLN=0` kept off after data proved standard in-place `addmm` is both faster (`-0.3s to -0.8s`) and bit-exact.
5. **7/7 Native CUDA 12.4.127 PTX 8.4 + `ptxas 12.4.99` `sm_89` Cubins (`1,143,912 B` total)**:
   - `conv3x3_nhwc`, `d384`, `eloftr_nhwc_v1`, `gjpeg_batch_420_v5`, `lg_sp_v1`, `tier0b_verify_v6`, `zncc_fused_2d_v2`.
   - `torch26_lint.py`: `checked=41 errors=0 warnings=0`.

## 3. Host 3-Dataset Verification (`CUDA_DISABLE_PTX_JIT=1`, 1,188 Queries Total)
| Dataset | Queries | `v65`/`v66` Baseline | PyTorch Score | Parity vs `v65 base2` | Speedup |
|---|---:|---|---|---|---|
| **`cal_v2`** | 152 | `R1=R5=A05=A75=1.0000` (`46.17s` v67) | **`R1=R5=A05=A75=1.0000`, `mIoU=0.983144`** | **`0` Top-1 flips**, `mb=0.7319px` | **`38.29–41.13s`** (`-5.0s` to `-7.9s` vs v67, `-20%` vs v66) |
| **`mirror`** | 200 | `R1=R5=A05=A75=1.0000` (`28.41s` v67) | **`R1=R5=A05=A75=1.0000`, `mIoU=0.999552`** | **`0` Top-1 flips**, `lk=True`, `mb=0.3126px` | **`20.77–22.00s`** (`-6.4s` to `-7.6s` vs v67, `-30%` vs v66) |
| **`1048x836`** | 836 | `R1=0.9749 (815/836)` `R5=0.9988` `A05/75=0.1663` `mIoU=0.254965` | **`R1=0.9785 (818/836)` `R5=0.9988` `A05/75=0.1699` `mIoU=0.256659`** | **`0` real Top-1 flips** (`+3` higher R1! All 15 diffs are `0.000` MAD byte-identical `cal_00xx`/`s3x_03xx` duplicate pairs) | Geometric stages (`s2b_geo+rescues+anom+tail`): **`59.70s (v66) -> 39.40s (runtime)` (`-34.0%`, `-42.1%` vs v65, even at 12% lower power `71.9W` vs `81.7W`!)** |

### Forensic Proof on the 15 `1048x836` Duplicate-Pair Swaps
- Every single one of the 15 Top-1 swaps on `1048x836` (`Q8,13,15,21,41,42,49,57,65,80,82,93,94,118,133`) is a tie between a `0.000` MAD byte-identical duplicate pair in `1048x836`'s `info.json` (`cal_0043`/`s3x_0309`, `cal_0048`/`s3x_0335`, `cal_0051`/`s3x_0349`, `cal_0058`/`s3x_0367`, `cal_0046`/`s3x_0328`, `cal_0061`/`s3x_0397`, `cal_0045`/`s3x_0327`, `cal_0052`/`s3x_0351`, `cal_0047`/`s3x_0333`).
- PyTorch picked the `cal` twin 9× vs `v65`'s 6× (**net `+3` higher R1: `818/836` vs `815/836`**), with **`0 / 836` non-duplicate Top-1 regressions** (`0 / 1,188` across all 3 datasets).

## 4. Offline Linux Torch 2.6.0 GPU Docker Smoke (`--gpus all --network none -e CUDA_DISABLE_PTX_JIT=1 -e CUDA_CACHE_DISABLE=1`)
- **[1/6] Archive**: SHA-256 and tag recorded in `torch.manifest.json`.
- **[2/6] `docker load`**: `39.15s` (`lattice-pair:torch`, `41790a1e3bc6`).
- **[3/6] Cold import + native cubins**: `IMPORT_MS total=1943.3ms`, **`CUBINS_OK 7/7 cold_ms=310.7ms nvrtc=None`**, `0` `ZM_STUB_HIT`.
- **[4/6] Linux Layer 1 `gzip -dc | sha256sum`**: `5.45s` (`a47e14c43a61b72c...`).
- **[5/6] PID-1 `prerun` + `docker exec` + `SIGTERM`**: `exec=50.00s`, `total=53.14s`, `stop=0.145s`, `ExitCode=0`, `/dev/shm/zmpre=CLEAN`, `0` `ZM_STUB_HIT`.
- **[6/6] Schema & `cal_v2` Docker Parity**: `/output_path` contains ONLY `pred.json`, schema valid, **`R1=1.0000, R5=1.0000, Acc05=1.0000, Acc75=1.0000, mIoU=0.983346`, `t1_diff_vs_v65=0`, `max_box_px_vs_v65=0.4653 px`**.

## 5. Calibrated Live RTX 4090 Projection
- `v66-fast` (live proven): `1.0000 / 46s`
- `previous runtime`: est. `~33–37s`
- **PyTorch**: **`~25–30s`** (combines `-34%` local+ELoFTR geometric speedup vs `v66-fast` + `-17% to -27%` host wall speedup vs `previous runtime` + 24 GB-only CUDA Graphs across DINOv2/SuperPoint/LightGlue/ELoFTR that did not activate on 8 GB laptop).
