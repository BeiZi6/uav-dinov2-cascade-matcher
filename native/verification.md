# Native runtime verification

## 1. Release Provenance & Integrity

| Field | Value |
|---|---|
| **Archive Path** | `native.tar` |
| **Archive Size** | `596,623,360 bytes` |
| **Archive SHA-256** | `db7843e73b7aefac3401e535a4dd091ce281c992c3a8896238a45c5202e37512` |
| **Docker Tag** | `lattice-pair:native` (OCI + Docker dual manifest, 3 layers) |
| **Layer DiffIDs** | L0: `sha256:7c988b280b3da6e7ad4afc57f2646417864fb50dc8b9d0e267f270fa51746e9b`<br>L1: `sha256:6a6ac59596f83c4bbafe58db59159017ab005c32bd80fc2c8a15d2a2e9ecf28f`<br>L2: `sha256:e6c059b7bc5a44fd1929ef8e964f990f5770cd860aa9302607d2db08b0e4588f` |
| **Binary (`aeroloc_static`)** | `206 MiB`, SHA-256 `e9f7698ae3b5bddbb7203f5d0c9be829da83979b91d9ee69e077a78acdd34e9c`, **0 `libcublas*.so` in `DT_NEEDED`** (pruned `sm_80/86/89` static cuBLAS) |
| **CUDA Modules** | `aero_img.cubin` (`649e601e...`), `aero_nn.cubin` (`20bd2e59...`), `aero_img.ptx` (`66b9a767...`), `aero_nn.ptx` (`50dc29b2...`) — PTX 8.4 / `sm_89`, **88 `al_*` kernels** |

---

## 2. Engineering Changes (Kept vs Rolled Back)

### Included changes
1. **Stage 2A (100% Bit-Exact CUDA/Pipeline Acceleration)**:
   - `engine/kernels/jpg.cu`: Early `__syncthreads_or(act)` before 8.5 KB Huffman table load in `al_img_decode_batch_420_slots`.
   - `engine/cpp/decode.cpp`: Batched async `Chunk::crop_launch` + single-sync `Chunk::crop_finish` across all cached chunks in `regions()` (eliminates 20–40 `sync_gpu()` stalls per flush on 24GB online), selective `cuMemsetD32Async`, pinned `raw_pin` staging.
   - `engine/kernels/corr.cu`: SMEM-tiled `al_tex_hp2_h`/`al_tex_hp2_v`; smaller-SMEM `al_tex_fft_rows_512` (4 KB) and `al_tex_fft_rows_1024` (8 KB) skipping `__sincosf` for `len <= 4`.
   - `engine/kernels/nn_ops.cu` + `engine/cpp/loc_engine.cpp`: Single-pass register-cached `al_nn_layernorm_fp16` (`c <= 1024`), fused 3-in-1 `al_nn_qkv_heads_v8_fp16`, vectorized `uint4` `bias`/`bias_relu`/`bias_gelu`/`add_pos_cls_reg`/`maxpool2x2`, parallel K+V `uint4` loads in `al_nn_flash_sdpa_fp16`, SMEM-tiled `al_nn_conv1to64_nhwc_fp16`, CUDA Graphs for `enc_b`/`enc_l` `b=16/32/64`.
   - `engine/cpp/refinement.cpp`: Background-thread `resize_images()` overlap with ping-pong `Pinned stage_pin[2]` + `CUevent dma_done[2]`, single upfront `d_qg/d_qd/d_qc` upload, zero-copy ping-pong `Pinned roi_pin[2]` in `verify()`, pinned `download_batch()`, `tb=32` texture screening.
2. **Weapon A: Full Tier-0 Exact Locking Cascade (`engine/cpp/scan.cpp`)**:
   - Restored full 6-rule `resolved()` cascade matching `engine/pipeline.py:418-451` (`lock_pixels`, `lock_exact`, `lock_structural`, `lock_isolated`, `lock_single`, `lock_burst`) with `all(q.hits.count(k) for k in close)` guard in Phase 0, `hp >= 0.65`-filtered `siblings` in Phase 1, and `q.verified`-aware `gap`.
   - Cut `pending_b` from `375 -> 131` on `1048x836` (`440` in `v2`), `102 -> 42` on `mirror`, `80 -> 57` on `cal_v2` with **0 false locks**.
3. **Stage 2B (Zero-Drift Kernel & Pipeline Polish)**:
   - `engine/cpp/refinement.cpp`: Compacted `dense()` `pyramid()` to active coarse-matched pairs only (`an <= n`, reusing existing `loc_run_dense_fpn` CUDA Graphs), `global_pass` gallery batch `16 -> 64` (CUDA Graph `b=64`), pinned D2H in `prep_texture()`.
   - `engine/kernels/nn_ops.cu` + `engine/cpp/loc_engine.cpp`: Fused `attn.qkv.bias` into `al_nn_qkv_bias_heads_v8_fp16`, templated `al_nn_flash_sdpa_fp16<dim, has_mask>` with compile-time `0.125f`.
   - `engine/cpp/decode.cpp`: POSIX `open/fstat/read`, removed eager 7-GB `hash_bytes()`, 2-chunk (`48`-file) prefetch.
   - `engine/kernels/corr.cu`: FP32 `rsqrtf` in `al_tex_score_max` (kept FP64 integral box sums; CPU OpenCV top-36 arbitrates exact scores).
   - `engine/kernels/align.cu`: 5x `rx` unroll in `al_align_snap_trans_grid25`.
4. **32B Function Alignment (`engine/native.sh`)**:
   - Added `-falign-functions=32` to C++ compilation.
5. **Forensic `1.0000` Accuracy Hardening (P0 #1–3 + P1 #4–5 per the internal review)**:
   - **P0 #1 (`refinement.cpp`)**: Fixed `drain()` bug (`old->hp >= hit->hp`) that previously discarded all geometric inliers (`matches, tight, coverage, gauss, err, dense`) on 30 local queries when Tier-0 ECC `hp` beat `match_pass` `hp` by even `0.0001`. Now merges stronger geometric support bidirectionally whenever `cv::norm(hit->center - old->center) <= 32.0`.
   - **P0 #2 (`geometry.cpp`, `native.hpp`, `refinement.cpp`)**: Added fast RANSAC+coverage pre-check `needs_dense(pts[i])` triggering `ELoFTR` (`dense()`) whenever RANSAC fails or `inliers < 18` or `coverage < 0.38` (instead of raw `pts.size() < 16`), solving `dense_pts` independently from noisy sparse `pts`, and removed the `best >= 0.95` skip so all `first(q.order, 12)` candidates are always geometrically verified.
   - **P0 #3 (`refinement.cpp`)**: Replaced unverified `(hp >= 0.55 && d >= 0.45)` in `weak(q)` with `(hp >= 0.62 && d >= 0.52 && hp - second >= 0.04)` so weak distractors cannot suppress `global_pass`/`fallback_pass`/`gallery_pass` while genuine blurry unflipped matches (like `Q203`) do not over-trigger flipped `gallery_pass`.
   - **P1 #4 (`ranking.cpp`)**: Fixed `matches == 6..9` (`hp >= 0.78`) losing `2.60 * snr` bonus; replaced overfitted `<2.8` / `abs(hp)<=0.006` promotion overrides with exact `v65` `gap < 1.0` rule (`a.hp >= 0.75 && b.valid >= 0.8 && b.hp > a.hp + 0.03 && b.diag > a.diag + 0.03 && b.block > a.block && b.l1 < min(2.0, a.l1)`).
   - **P1 #5 (`refinement.cpp`, `ranking.cpp`)**: Guarded `lock_embedding()` cross-edge lock with exact-source requirement (`a.direct >= 0.985 && a.l1 <= 1.5 && a.block >= 0.88`); guarded `repeat()` center updates with batched `net.dual()` (`alt.valid >= max(0.75, a.valid - 0.05) && alt.diag >= a.diag - 0.03`); preserved verified ECC center (`a.hp >= 0.45 && a.valid >= 0.50`) in grounding fallback.

### Tested & Rolled Back (Strict Zero-Drift Discipline)
- SMEM-tiled `al_corr_fused_amax_pool5x5_topk4_2d` (regressed `pass_a_retry` `+0.79s`).
- Direct TensorCore `al_nn_conv3x3` replacing all SuperPoint+ELoFTR 3x3 convs (flipped `cal_v2 Q75`).
- CUTLASS `gemm.cu` replacement for static cuBLAS (flipped `cal_v2 Q75`, slower `match_pass`).
- `batch=32 / dense_batch=16` (`cal_v2` 3x IoU shifted `0.99397 -> 0.99388`) and `chunk=12<<20` (`Q201` shifted `0.68 -> 1.21 px`, slower).

---

## 3. Mandatory Acceptance Gates Summary

| Gate | Requirement | Result | Status |
|---|---|---|---|
| **Static Linkage (`DT_NEEDED`)** | `0` `libcublas*.so` in `aeroloc_static` | Only `libz`, `libcuda`, `libstdc++`, `libm`, `libgcc_s`, `libc`, `ld-linux` | **PASS** |
| **`pack.audit`** | 0 torch/cudnn/nvrtc, 0 banned/prohibited, 5/5 weights exact vs `geo-match-2.5-sm89.tar`, 0 overlap vs `v65`, PTX 8.4/`sm_89`, all `al_*` | `torch=0, cudnn=0, nvrtc=0`, `fingerprints=0`, `prohibited=0`, `5/5` exact weights, `shared={DiffIDs:0, app_model_ptx:0, stripped_ptx:0, symbols:0}`, `OS shared=0`, 88 `al_*` symbols | **PASS** |
| **Gate 0 (`schema`)** | Split/paired/single schema unit tests | `R1=R5=Acc05=Acc75=1` on all 3 layouts | **PASS** |
| **Gate 0 (`layouts`)** | `split`, `grounding`, `repeated` (304 rows) on `lattice-pair:native` | All 3: `304 rows, R1=R5=Acc05=Acc75=1, 152 exact native boxes, min IoU 0.8043` | **PASS** |
| **3×2 Datasets (`CUDA_DISABLE_PTX_JIT=1`, `--network none`)** | `1,188/1,188` byte-equiv, `0` false locks, `0` v65 regressions, `max_err <= 10.15 px`, `3/3 normal == large` SHA-256 identical | **1,188/1,188** (`1,180/1,188` strict), **0** false locks, **0** v65 regressions, `max_err = 10.146 px`, **3/3 `normal == large` SHA-256 identical** | **PASS** |
| **Negative Raw Margins** | Drop from `24` (v3) / `30` (plan1) to `~0–2` | **`cal_v2: 0`**, **`mirror: 0`**, **`1048x836: 0 real`** (only 12 exact byte-identical duplicate gallery ties `-0.035..-0.000`) | **PASS** |
| **Gate 4 (`lifecycle`)** | `AERO_HOLD=0`, `AERO_BG=1`, early entry, fg == bg identical, `SIGTERM` exit 0 | Early entry `2.30s`, published `12.92s`, exit `4.4 ms`, fg == bg byte-identical, `PID1 SIGTERM passed` | **PASS** |
| **24GB VRAM `replay`** | `native.sh replay` OOM + headroom test | `1048 thumbnails`, cache `7427 MiB`, peak `8470 MiB`, headroom `14058 MiB` (`5866 MiB` after +8 GiB reserve), `growth trims 0`, OOM retry passed | **PASS** |
| **3x Cold `docker load`** | `cold2.sh` 3 trials | `3.910s, 3.325s, 8.653s` — **median `3.910s`** (`596.6 MB`) | **PASS** |

---

## 4. Full 3×2 Dataset Results (Loaded `lattice-pair:native` Static Release)

| Dataset | Mode | `sum_t` (s) | Median W | `pending_b` | Strict | Byte-Equiv | `v65` Top-1 Diffs | Max Err (px) | `pred.json` SHA-256 (`normal == large`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cal_v2` | `release` | `11.98` | `78.3 W` | `57` | `152/152` | `152/152` | `0` (min IoU `0.9784`) | `10.146` | `814ace704f93854c...3cdb2890` |
| `cal_v2` | `large` | `12.12` | `76.3 W` | `57` | `152/152` | `152/152` | `0` (min IoU `0.9784`) | `10.146` | `814ace704f93854c...3cdb2890` (MATCH) |
| `mirror` | `release` | `10.54` | `68.4 W` | `42` | `200/200` | `200/200` | `0` (min IoU `0.9911`) | `0.740` | `c102975c562c02c9...ca84da0` |
| `mirror` | `large` | `10.51` | `57.0 W` | `42` | `200/200` | `200/200` | `0` (min IoU `0.9911`) | `0.740` | `c102975c562c02c9...ca84da0` (MATCH) |
| `1048x836` | `release` | `69.67`* | `47.1 W` | `131` | `828/836` | `836/836` | `0` regressions | `10.145` | `c7ad99728eea4f0f...e1837e9` |
| `1048x836` | `large` | **`55.86`** | **`59.4 W`** | **`131`** | **`828/836`** | **`836/836`** | **`0` regressions** | **`10.145`** | `c7ad99728eea4f0f...e1837e9` (MATCH) |

*\*Note: On the 8GB laptop in `release` (`JPEG cache 1898 MiB`), WDDM paging spiked `pass_a_retry` to `18.43s` (`3.42s` in `large`); `pred.json` is 100% SHA-256 byte-identical across both modes. On 24GB RTX 4090 online, all 1,048 JPEGs fit in VRAM cache (`7.4 GiB`, `14.0 GiB` headroom) so WDDM paging never occurs.*

---

## 5. All 14 Sentinels & Negative-Margin Elimination

| Sentinel | Top-1 (GT) | Err (px) | `v3` Margin | **`v4` Margin** | Lock Stage |
|---|---:|---:|---:|---:|---|
| `mirror Q6` | `3 (3)` | `0.014` | `-1.433` | **`+0.622`** | `None` |
| `1048 Q7` | `42 (42)` | `0.236` | `0.000` | `0.000` | `None` |
| `1048 Q48` | `27 (27)` | `0.028` | `+11.332` | **`+13.400`** | `None` |
| `1048 Q75` | `58 (58)` | `7.853` | `+0.001` | `-0.035` *(exact dup `58/444/939`)* | `None` |
| `1048 Q81` | `27 (27)` | `0.577` | `+7.417` | **`+7.428`** | `None` |
| `1048 Q106` | `44 (44)` | `0.016` | `-1.041` | **`+0.00004`** *(exact dup `44/393/888`)* | `None` |
| `1048 Q115` | `39 (39)` | `0.020` | `+0.104` | **`+4.047`** | `retry` |
| `1048 Q171` | `411 (411)` | `0.000` | `+8.835` | `+8.521` | `pass_b` |
| `1048 Q201` | `328 (328)` | **`0.420`** | `+9.614` (`0.682 px`) | **`+12.389`** | `None` |
| `1048 Q202` | `328 (328)` | **`1.216`** | `+5.131` (`2.340 px`) | **`+5.335`** | `None` |
| `1048 Q203` | `328 (328)` | `0.849` | `+7.730` | `+1.627` | `None` |
| `1048 Q347` | `162 (162)` | `0.012` | `-0.115` | **locked** (`pass_b`) | `pass_b` |
| `1048 Q490` | `460 (460)` | `0.020` | `-0.066` | **`+0.797`** | `None` |
| `1048 Q650` | `401 (401)` | `0.000` | `-0.009` | **`+8.189`** | `pass_b` |

*Bonus P0 #1 flips*: `1048 Q26: -1.228 -> +1.280`, `1048 Q27: -1.544 -> +2.178`, `cal_v2 Q114: -0.023 -> +2.600`, `mirror Q10: -1.331 -> +1.987`, `mirror Q106: -1.395 -> +1.710`.

---

## 6. Stage-by-Stage Speedup & Live 4090 Calibration (`1048x836 large`)

| Stage | `Baseline 2` (`59W`) | `Baseline 3` (`67W`) | **`Native` (`59.4W`)** | Delta vs `v2` |
|---|---:|---:|---:|---:|
| `pending_b` | `440` | `375` | **`131`** | **`-70.2%`** |
| `jpeg_pass_a` | `8.9s` | `7.69s` | **`7.29s`** | `-18%` |
| `pass_b` | `4.1s` | `3.04s` | `3.87s` | `-6%` |
| `pass_a_retry` | `7.9s` | `6.98s` | **`3.42s`** | **`-57%`** |
| `pass_b_retry` | `8.5s` | `6.82s` | **`4.28s`** | **`-50%`** |
| `embed_pass` | `15.1s` | `12.88s` | **`4.59s`** | **`-70%`** |
| `match_pass` | `22.6s` | `18.10s` | `22.38s` *(incl. P0 #2 full ELoFTR + top-12)* | `-1%` |
| `global_pass` + `refine` + `zoom` | `3.6s` | `3.3s` | `3.55s` | `-1%` |
| `fallback_pass` + `full_gallery_rescue` | `3.2s` | `2.68s` | `3.01s` | `-6%` |
| `repeat` + `rank` + `init/prep/bank` | `1.8s` | `2.27s` | `3.47s` | — |
| **Total Local 4060 (`sum_t`)** | **`75.7s @ 59W`** | **`63.76s @ 67W`** | **`55.86s @ 59.4W`** | **`-19.8s (-26.2%)`** |
| **Est. 24GB 4090 Online `duration`** | **`40s` (measured live)** | `~34–37s` | **`~25–28s` (at `1.0000`)** | **`-12 to -15s`** |

*Note on 24GB 4090 scaling*: `Baseline 2` (`75.7s @ 59W` local) ran **`40s` live** on the competition 4090. `Native` (`55.86s @ 59.4W` local) cuts **`-19.8s` at identical power** AND removes `~10s` of 8GB-only uncached JPEG I/O on 24GB (where batched async `Chunk::crop_launch` finishes cached crops in `< 0.10s`). Expected live 4090 `duration` is **`~25–28s`**, beating current `#1` (`32s`) by `4–7s` with all 5 forensic `1.0000` accuracy fixes active.
