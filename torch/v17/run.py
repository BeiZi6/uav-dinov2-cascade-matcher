from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import time

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_ROOT = os.path.dirname(os.path.abspath(__file__))
if not sys.path or sys.path[0] != _ROOT:
    sys.path.insert(0, _ROOT)


_PROFILES: dict[str, dict[str, str]] = {
    "v60_sub30": {
        "ZM_FORK_AFFINITY": "1",
        "ZM_CPU_FORK": "0",
        "ZM_CPU_FORK_MAX": "96",
        "ZM_FORK_CACHE_MB": "192",
        "ZM_T0_GPU_JPEG": "1",
        "ZM_T0_FUSED_ZNCC": "1",
        "ZM_T0_P1_BURST_EXACT": "1",
        "ZM_PRELOAD_GPU_OVERLAP": "1",
        "ZM_FP8_DINO": "0",
        "ZM_DEFER_TAIL": "1",
        "ZM_EL_SPARSE_FPN": "1",
        "ZM_EL_BOUND_FINE": "1",
        "ZM_EL_DEFER_FINE": "1",
        "ZM_S2B_PAIR_EL_SKIP": "1",
        "ZM_P2_DEFER_EL": "1",
        "ZM_T0_STREAM": "1",
        "ZM_T0_TWOPHASE": "1",
        "ZM_T0_OVERLAP": "1",
        "ZM_T0_P1_SINGLE": "1",
        "ZM_T0B_HALF_ECC": "1",
        "ZM_KEEP_SMALLS8": "1",
        "ZM_T2_GPU_S4": "1",
        "ZM_T2_PRE_RES": "224",
        "ZM_T2_PRESCREEN_K": "80",
        "ZM_T2_S0_K": "32",
        "ZM_T0_GPU_D384": "1",
        "ZM_T0C_B2_THR": "0.35",
        "ZM_SP_NHWC_CUDA": "1",
        "ZM_EL_NHWC_CUDA": "0",
        "ZM_T0_PERSIST_PRESYNC": "1",
        "ZM_DG_GPU_ROI": "1",
        "ZM_S2C_B2_THR": "0.42",
        "ZM_P2_SKIP_BURST_ALIGN": "1",
        "ZM_P2_EL_SKIP_INL": "18",
        "ZM_P2_EL_SKIP_COV": "0.38",
        "ZM_S2B_PAIR_EL_SKIP_INL": "20",
        "ZM_S2B_PAIR_EL_SKIP_COV": "0.40",
        "ZM_P2_BURST_CAP": "12",
        "ZM_T0C_NARROW_MIN": "4",
        "ZM_T0C_NARROW_PAD": "1",
        "ZM_RESCUE_TILE_RES": "252",
        "ZM_ANOM_LG_SKIP_EL": "1",
        "ZM_T2_TILE_RES": "252",
        "ZM_T2_FAST_CFG": "1",
        "ZM_T2_TOP_K": "24",
        "ZM_T2_ALIGN_K": "16",
        "ZM_T2_LOCAL_K": "16",
        "ZM_T2_ELOFTR_K": "10",
        "ZM_T2_S15_MIN_Q": "4",
        "ZM_DENSE_RK": "26",
        "ZM_ALIGN_RES": "196",
        "ZM_S2A_B2_THR": "0.52",
        "ZM_EL_SKIP_INL": "18",
        "ZM_P2_SKIP_INL": "18",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_TPL13_GPU_FFT": "0",
        "ZM_ROMA_CASCADE_K": "0",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "12",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.91",
        "ZM_T0C_S_DD": "0.90",
        "ZM_T0C_S_L1": "3.5",
        "ZM_T0C_S_MB": "0.75",
        "ZM_T0C_B_HP": "0.93",
        "ZM_T0C_B_DD": "0.90",
        "ZM_T0C_B_L1": "3.5",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_MIN_Q": "4",
        "ZM_T1_NO_INFLATE": "1",
        "ZM_S2B_EL_SKIP_INL": "18",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.90",
        "ZM_T1_LGFAST_DD": "0.88",
        "ZM_T1_LGFAST_L1": "3.5",
        "ZM_T1_LGFAST_MB": "0.68",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v59_sub30": {
        "ZM_FORK_AFFINITY": "1",
        "ZM_CPU_FORK": "1",
        "ZM_CPU_FORK_MAX": "96",
        "ZM_FORK_CACHE_MB": "256",
        "ZM_T0_GPU_JPEG": "0",
        "ZM_T0_FUSED_ZNCC": "1",
        "ZM_PRELOAD_GPU_OVERLAP": "1",
        "ZM_FP8_DINO": "0",
        "ZM_EL_BOUND_FINE": "1",
        "ZM_EL_DEFER_FINE": "1",
        "ZM_T0_STREAM": "1",
        "ZM_T0_TWOPHASE": "1",
        "ZM_T0_OVERLAP": "1",
        "ZM_T0_P1_SINGLE": "1",
        "ZM_T0B_HALF_ECC": "1",
        "ZM_KEEP_SMALLS8": "1",
        "ZM_T2_PRESCREEN_K": "160",
        "ZM_T2_FAST_CFG": "1",
        "ZM_T2_TOP_K": "24",
        "ZM_T2_ALIGN_K": "20",
        "ZM_T2_LOCAL_K": "20",
        "ZM_T2_ELOFTR_K": "14",
        "ZM_T2_S15_MIN_Q": "4",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_TPL13_GPU_FFT": "0",
        "ZM_ROMA_CASCADE_K": "0",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "12",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.91",
        "ZM_T0C_S_DD": "0.90",
        "ZM_T0C_S_L1": "3.5",
        "ZM_T0C_S_MB": "0.75",
        "ZM_T0C_B_HP": "0.93",
        "ZM_T0C_B_DD": "0.90",
        "ZM_T0C_B_L1": "3.5",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_MIN_Q": "4",
        "ZM_T1_NO_INFLATE": "1",
        "ZM_S2B_EL_SKIP_INL": "24",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.90",
        "ZM_T1_LGFAST_DD": "0.88",
        "ZM_T1_LGFAST_L1": "3.5",
        "ZM_T1_LGFAST_MB": "0.68",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v49_apex": {
        "ZM_FORK_AFFINITY": "1",
        "ZM_CPU_FORK_MAX": "112",
        "ZM_T0_STREAM": "1",
        "ZM_T0_TWOPHASE": "1",
        "ZM_T0_OVERLAP": "1",
        "ZM_T0_P1_SINGLE": "1",
        "ZM_T0B_HALF_ECC": "1",
        "ZM_KEEP_SMALLS8": "1",
        "ZM_T2_PRESCREEN_K": "220",
        "ZM_T2_FAST_CFG": "1",
        "ZM_T2_TOP_K": "24",
        "ZM_T2_ALIGN_K": "20",
        "ZM_T2_LOCAL_K": "20",
        "ZM_T2_ELOFTR_K": "14",
        "ZM_T2_S15_MIN_Q": "4",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_TPL13_GPU_FFT": "0",
        "ZM_ROMA_CASCADE_K": "0",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "12",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.93",
        "ZM_T0C_S_DD": "0.91",
        "ZM_T0C_S_L1": "3.0",
        "ZM_T0C_S_MB": "0.80",
        "ZM_T0C_B_HP": "0.992",
        "ZM_T0C_B_DD": "0.990",
        "ZM_T0C_B_L1": "1.2",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_MIN_Q": "4",
        "ZM_T1_NO_INFLATE": "1",
        "ZM_S2B_EL_SKIP_INL": "24",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.92",
        "ZM_T1_LGFAST_DD": "0.90",
        "ZM_T1_LGFAST_L1": "3.0",
        "ZM_T1_LGFAST_MB": "0.72",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v46_mach_tar": {
        "ZM_FORK_AFFINITY": "1",
        "ZM_CPU_FORK_MAX": "112",
        "ZM_T0_STREAM": "1",
        "ZM_T0_TWOPHASE": "1",
        "ZM_T0_OVERLAP": "1",
        "ZM_T0_P1_SINGLE": "1",
        "ZM_T0B_HALF_ECC": "1",
        "ZM_KEEP_SMALLS8": "1",
        "ZM_T2_PRESCREEN_K": "220",
        "ZM_T2_FAST_CFG": "1",
        "ZM_T2_TOP_K": "24",
        "ZM_T2_ALIGN_K": "20",
        "ZM_T2_LOCAL_K": "20",
        "ZM_T2_ELOFTR_K": "14",
        "ZM_T2_S15_MIN_Q": "4",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "12",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.93",
        "ZM_T0C_S_DD": "0.91",
        "ZM_T0C_S_L1": "3.0",
        "ZM_T0C_S_MB": "0.80",
        "ZM_T0C_B_HP": "0.992",
        "ZM_T0C_B_DD": "0.990",
        "ZM_T0C_B_L1": "1.2",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_MIN_Q": "4",
        "ZM_T1_NO_INFLATE": "1",
        "ZM_S2B_EL_SKIP_INL": "24",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.92",
        "ZM_T1_LGFAST_DD": "0.90",
        "ZM_T1_LGFAST_L1": "3.0",
        "ZM_T1_LGFAST_MB": "0.72",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v45a_sub60_safe": {
        "ZM_FORK_AFFINITY": "1",
        "ZM_CPU_FORK_MAX": "64",
        "ZM_T0_STREAM": "1",
        "ZM_T0_TWOPHASE": "1",
        "ZM_T0_P1_SINGLE": "1",
        "ZM_T0B_HALF_ECC": "1",
        "ZM_KEEP_SMALLS8": "1",
        "ZM_T2_PRESCREEN_K": "320",
        "ZM_T2_FAST_CFG": "1",
        "ZM_T2_TOP_K": "24",
        "ZM_T2_ALIGN_K": "20",
        "ZM_T2_LOCAL_K": "20",
        "ZM_T2_ELOFTR_K": "14",
        "ZM_T2_S15_MIN_Q": "4",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "16",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.93",
        "ZM_T0C_S_DD": "0.91",
        "ZM_T0C_S_L1": "3.0",
        "ZM_T0C_S_MB": "0.80",
        "ZM_T0C_B_HP": "0.992",
        "ZM_T0C_B_DD": "0.990",
        "ZM_T0C_B_L1": "1.2",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_MIN_Q": "4",
        "ZM_T1_NO_INFLATE": "0",
        "ZM_S2B_EL_SKIP_INL": "24",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.92",
        "ZM_T1_LGFAST_DD": "0.90",
        "ZM_T1_LGFAST_L1": "3.0",
        "ZM_T1_LGFAST_MB": "0.72",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "1",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v45b_sub60_mach": {
        "ZM_FORK_AFFINITY": "1",
        "ZM_CPU_FORK_MAX": "64",
        "ZM_T0_STREAM": "1",
        "ZM_T0_TWOPHASE": "1",
        "ZM_T0_P1_SINGLE": "1",
        "ZM_T0B_HALF_ECC": "1",
        "ZM_KEEP_SMALLS8": "1",
        "ZM_T2_PRESCREEN_K": "220",
        "ZM_T2_FAST_CFG": "1",
        "ZM_T2_TOP_K": "24",
        "ZM_T2_ALIGN_K": "20",
        "ZM_T2_LOCAL_K": "20",
        "ZM_T2_ELOFTR_K": "14",
        "ZM_T2_S15_MIN_Q": "4",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "12",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.91",
        "ZM_T0C_S_DD": "0.90",
        "ZM_T0C_S_L1": "3.5",
        "ZM_T0C_S_MB": "0.75",
        "ZM_T0C_B_HP": "0.93",
        "ZM_T0C_B_DD": "0.90",
        "ZM_T0C_B_L1": "3.5",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_MIN_Q": "4",
        "ZM_T1_NO_INFLATE": "1",
        "ZM_S2B_EL_SKIP_INL": "24",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.90",
        "ZM_T1_LGFAST_DD": "0.88",
        "ZM_T1_LGFAST_L1": "3.5",
        "ZM_T1_LGFAST_MB": "0.68",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v44_sub95": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "16",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.91",
        "ZM_T0C_S_DD": "0.90",
        "ZM_T0C_S_L1": "3.5",
        "ZM_T0C_S_MB": "0.75",
        "ZM_T0C_B_HP": "0.93",
        "ZM_T0C_B_DD": "0.90",
        "ZM_T0C_B_L1": "3.5",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.90",
        "ZM_T1_LGFAST_DD": "0.88",
        "ZM_T1_LGFAST_L1": "3.5",
        "ZM_T1_LGFAST_MB": "0.68",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_SMART_FLIPS": "1",
        "ZM_SEM_SKIP_SOLVED": "1",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v43_killshot": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "2",
        "ZM_T0B_LAZY_FULL": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_THR": "0.955",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "16",
        "ZM_V36_EXACT_ECC": "0",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.96",
        "ZM_T0C_S_DD": "0.94",
        "ZM_T0C_S_L1": "2.5",
        "ZM_T0C_S_MB": "0.85",
        "ZM_T0C_B_HP": "0.992",
        "ZM_T0C_B_DD": "0.990",
        "ZM_T0C_B_L1": "1.2",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.96",
        "ZM_T1_LGFAST_DD": "0.94",
        "ZM_T1_LGFAST_L1": "2.5",
        "ZM_T1_LGFAST_MB": "0.85",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_S2B_STRICT_RESCUE": "1",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v42a_sub90": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "0",
        "ZM_T0B_LAZY_FULL": "1",
        "ZM_T0_P2_SKIP_GAP": "2",
        "ZM_T0_P2_GAP_MIN": "0.925",
        "ZM_T0_P2_THR": "0.95",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "16",
        "ZM_V36_EXACT_ECC": "2",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.93",
        "ZM_T0C_S_DD": "0.91",
        "ZM_T0C_S_L1": "3.5",
        "ZM_T0C_S_MB": "0.78",
        "ZM_T0C_B_HP": "0.93",
        "ZM_T0C_B_DD": "0.90",
        "ZM_T0C_B_L1": "4.0",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.91",
        "ZM_T1_LGFAST_DD": "0.88",
        "ZM_T1_LGFAST_L1": "3.5",
        "ZM_T1_LGFAST_MB": "0.68",
        "ZM_T1_ALLOW_FLIPS": "0",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "16",
        "ZM_T1_RAW_K": "12",
        "ZM_T1_ALIGN_K": "14",
        "ZM_T1_LOCAL_K": "14",
        "ZM_T1_ELOFTR_K": "8",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "4",
        "ZM_T1_BAND_CAP": "24",
    },
    "v42b_mach80": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_P2_PREFILTER": "0",
        "ZM_T0B_LAZY_FULL": "1",
        "ZM_T0_P2_SKIP_GAP": "2",
        "ZM_T0_P2_GAP_MIN": "0.91",
        "ZM_T0_P2_THR": "0.92",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "16",
        "ZM_V36_EXACT_ECC": "2",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "0",
        "ZM_T0C_SAFE": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0C_FFTLOCK": "0",
        "ZM_T0C_S_HP": "0.90",
        "ZM_T0C_S_DD": "0.89",
        "ZM_T0C_S_L1": "4.5",
        "ZM_T0C_S_MB": "0.70",
        "ZM_T0C_B_HP": "0.90",
        "ZM_T0C_B_DD": "0.88",
        "ZM_T0C_B_L1": "5.0",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "24",
        "ZM_T1_LGFAST_FFT": "0",
        "ZM_T1_LGFAST_HP": "0.88",
        "ZM_T1_LGFAST_DD": "0.86",
        "ZM_T1_LGFAST_L1": "4.5",
        "ZM_T1_LGFAST_MB": "0.60",
        "ZM_T1_ALLOW_FLIPS": "0",
        "ZM_S2B_STRICT_RESCUE": "2",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_HALF_OPT": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
    "v41a_pure100": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_TIER0C": "0",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0_P1_FASTLOCK": "0",
        "ZM_T0_P1_EXPAND": "0",
        "ZM_T0_P2_PREFILTER": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_V36_EXACT_ECC": "1",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_S2B_STRICT_RESCUE": "1",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_HALF_OPT": "0",
    },
    "v41b_mach100": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_TIER0C": "1",
        "ZM_T0C_ULTRA": "1",
        "ZM_T0C_AFFINE": "0",
        "ZM_T0_P1_FASTLOCK": "1",
        "ZM_T0_P1_EXPAND": "0",
        "ZM_T0_P2_PREFILTER": "0",
        "ZM_T0_P2_SKIP_GAP": "0",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_V36_EXACT_ECC": "1",
        "ZM_T1_ALLOW_FLIPS": "1",
        "ZM_S2B_STRICT_RESCUE": "1",
        "ZM_CLEAN_SEM_WIN": "0",
        "ZM_HALF_OPT": "1",
    },
    "v40a_lossless": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
    },
    "v40b_fftlock": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0C_FFTLOCK": "1",
        "ZM_T0C_FFT_HP": "0.70",
        "ZM_T0C_FFT_DD": "0.78",
    },
    "v40c_lgfast": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0C_FFTLOCK": "1",
        "ZM_T0C_FFT_HP": "0.70",
        "ZM_T0C_FFT_DD": "0.78",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "10",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_HP": "0.85",
        "ZM_T1_LGFAST_DD": "0.82",
    },
    "v40d_turbo": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0C_FFTLOCK": "1",
        "ZM_T0C_FFT_HP": "0.70",
        "ZM_T0C_FFT_DD": "0.78",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "10",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_HP": "0.85",
        "ZM_T1_LGFAST_DD": "0.82",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_T1_TOP_K": "20",
        "ZM_T1_ALIGN_K": "18",
        "ZM_T1_LOCAL_K": "16",
        "ZM_T1_ELOFTR_K": "10",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "6",
        "ZM_T1_BAND_CAP": "30",
    },
    "v40e_hyper": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_MAX_CAND": "24",
        "ZM_T0C_FFTLOCK": "1",
        "ZM_T0C_FFT_HP": "0.66",
        "ZM_T0C_FFT_DD": "0.74",
        "ZM_T0C_BURST_PLUS": "1",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "10",
        "ZM_T1_LGFAST_INL": "28",
        "ZM_T1_LGFAST_FFT": "1",
        "ZM_T1_LGFAST_HP": "0.78",
        "ZM_T1_LGFAST_DD": "0.76",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_T1_TOP_K": "16",
        "ZM_T1_ALIGN_K": "14",
        "ZM_T1_LOCAL_K": "14",
        "ZM_T1_ELOFTR_K": "8",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "4",
        "ZM_T1_BAND_CAP": "24",
    },
    "v40f_mach10": {
        "ZM_CPU_FORK_MAX": "128",
        "ZM_T0_P1_EXPAND": "1",
        "ZM_T0_STREAM": "1",
        "ZM_PRELOAD_MATCHERS": "1",
        "ZM_ASYNC_RANSAC": "1",
        "ZM_T0_P2_STRIDE": "2",
        "ZM_T0_P2_THR": "0.91",
        "ZM_T0_MAX_CAND": "16",
        "ZM_T0C_FFTLOCK": "1",
        "ZM_T0C_FFT_HP": "0.66",
        "ZM_T0C_FFT_DD": "0.74",
        "ZM_T0C_BURST_PLUS": "1",
        "ZM_T1_LGFAST": "1",
        "ZM_T1_LGFAST_K": "8",
        "ZM_T1_LGFAST_INL": "24",
        "ZM_T1_LGFAST_FFT": "1",
        "ZM_T1_LGFAST_HP": "0.78",
        "ZM_T1_LGFAST_DD": "0.76",
        "ZM_ANOM_V0_FIRST": "1",
        "ZM_T1_TOP_K": "14",
        "ZM_T1_RAW_K": "10",
        "ZM_T1_ALIGN_K": "12",
        "ZM_T1_LOCAL_K": "12",
        "ZM_T1_ELOFTR_K": "6",
        "ZM_T1_S2A_B2_K": "4",
        "ZM_T1_PASS2_K": "3",
        "ZM_T1_BAND_CAP": "20",
    },
}

DEFAULT_PROFILE = "v49_apex"


def _apply_profile() -> None:
    prof = (os.environ.get("ZM_PROFILE") or DEFAULT_PROFILE).strip()
    for k_p, v_p in _PROFILES.get(prof, {}).items():
        os.environ.setdefault(k_p, v_p)


def _pre_read(pre_dir: str, name: str) -> str:
    try:
        with open(os.path.join(pre_dir, name), "rb") as f:
            return f.read().decode("ascii", "replace").strip()
    except OSError:
        return ""


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
        try:
            with open(stat_path, "rb") as f:
                st = f.read()
            state = st[st.rindex(b")") + 2 : st.rindex(b")") + 3]
            return state not in (b"Z", b"X")
        except (OSError, ValueError):
            return False
    if os.name == "nt":
        import ctypes

        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok and code.value == 259)
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _reclaim_worker(wpid: int, zpid: int, grace_s: float = 0.5, hard_wait_s: float = 10.0) -> None:
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    for sig, wait_lim in ((signal.SIGTERM, grace_s), (sigkill, hard_wait_s)):
        targets = [p for p in (zpid, wpid) if p > 0 and _pid_alive(p)]
        if not targets:
            return
        for p in targets:
            if p == zpid and hasattr(os, "killpg"):
                try:
                    os.killpg(p, sig)
                except OSError:
                    pass
            try:
                os.kill(p, sig)
            except OSError:
                pass
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait_lim:
            if not any(_pid_alive(p) for p in targets):
                return
            time.sleep(0.01)


def _wait_pre(pre_dir: str, timeout_s: float, start_grace_s: float = 15.0) -> tuple[int | None, int, int]:
    t0 = time.monotonic()
    wpid = 0
    zpid = 0
    while True:
        rc_s = _pre_read(pre_dir, "rc")
        if rc_s:
            rc = int(rc_s) if rc_s.lstrip("-").isdigit() else None
            return rc, wpid, zpid
        if wpid == 0:
            parts = _pre_read(pre_dir, "pid").split()
            if len(parts) == 2 and all(x.isdigit() for x in parts):
                wpid, zpid = int(parts[0]), int(parts[1])
        el = time.monotonic() - t0
        if wpid > 0:
            if not _pid_alive(wpid) and (zpid <= 0 or not _pid_alive(zpid)):
                rc_s = _pre_read(pre_dir, "rc")
                rc = int(rc_s) if rc_s and rc_s.lstrip("-").isdigit() else None
                return rc, wpid, zpid
        elif el > start_grace_s:
            return None, 0, 0
        if el > timeout_s:
            return None, wpid, zpid
        time.sleep(0.005)


def _publish_pred_atomic(out_dir: str, data: bytes) -> None:
    os.makedirs(out_dir, exist_ok=True)
    pred_path = os.path.join(out_dir, "pred.json")
    tmp_path = f"{pred_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    for _ in range(20):
        try:
            os.replace(tmp_path, pred_path)
            return
        except OSError:
            time.sleep(0.005)
    with open(pred_path, "wb") as f:
        f.write(data)
    try:
        os.remove(tmp_path)
    except OSError:
        pass


def _clear_dir_contents(path: str) -> None:
    try:
        for entry in os.listdir(path):
            full = os.path.join(path, entry)
            if os.path.isdir(full) and not os.path.islink(full):
                shutil.rmtree(full, ignore_errors=True)
            else:
                try:
                    os.remove(full)
                except OSError:
                    pass
    except OSError:
        pass


def _try_consume_prerun() -> tuple[bool, str | None]:
    if os.environ.get("ZM_BOOT_MODE", "").strip().lower() != "prerun":
        return False, None
    if os.environ.get("ZM_PRE_WORKER", "0").strip() == "1":
        return False, None
    pre_dir = os.environ.get("ZM_PRE_DIR", "/dev/shm/zmpre")
    parent = os.path.dirname(os.path.abspath(pre_dir))
    if not parent or not os.path.isdir(parent):
        return False, None
    try:
        os.mkdir(pre_dir, 0o755)
        return False, pre_dir
    except FileExistsError:
        pass
    except OSError:
        return False, None

    timeout_s = float(os.environ.get("ZM_PRE_TIMEOUT", "1800"))
    start_grace_s = float(os.environ.get("ZM_PRE_START_GRACE", "15"))
    inp = os.environ.get("ZM_IN", "/input_path")
    out = os.environ.get("ZM_OUT", "/output_path")
    wpid = zpid = 0
    try:
        rc, wpid, zpid = _wait_pre(pre_dir, timeout_s=timeout_s, start_grace_s=start_grace_s)
        log_path = os.path.join(pre_dir, "log")
        try:
            with open(log_path, "rb") as f:
                log_bytes = f.read()
            if log_bytes:
                sys.stdout.write(log_bytes.decode("utf-8", "replace"))
                sys.stdout.flush()
        except OSError:
            pass

        pre_inp = _pre_read(pre_dir, "inp")
        pred_src = os.path.join(pre_dir, "pred.json")
        if rc == 0 and pre_inp == inp and os.path.isfile(pred_src):
            with open(pred_src, "rb") as f:
                data = f.read()
            if data:
                parsed = json.loads(data.decode("utf-8"))
                if isinstance(parsed, list) and len(parsed) > 0:
                    _publish_pred_atomic(out, data)
                    shutil.rmtree(pre_dir, ignore_errors=True)
                    return True, None
        print(
            f"[run.py] prerun unusable (rc={rc}, inp={pre_inp!r} vs {inp!r}); reclaiming and running cold",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        print(f"[run.py] prerun handoff error ({exc!r}); reclaiming and running cold", file=sys.stderr, flush=True)

    if wpid == 0:
        parts = _pre_read(pre_dir, "pid").split()
        if len(parts) == 2 and all(x.isdigit() for x in parts):
            wpid, zpid = int(parts[0]), int(parts[1])
    _reclaim_worker(wpid, zpid)
    _clear_dir_contents(pre_dir)
    return False, pre_dir


def _post_sleep_s() -> float:
    if os.environ.get("ZM_PRE_WORKER", "0").strip() == "1":
        return 0.0
    raw = os.environ.get("ZM_POST_SLEEP_S", "0").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    return val if val > 0.0 else 0.0


def main() -> None:
    _apply_profile()
    fast_exit = os.environ.get("ZM_FAST_EXIT", "1").strip().lower() not in ("0", "false", "no", "off")
    if fast_exit:
        os.environ["ZM_FAST_EXIT_ACTIVE"] = "1"
    used_pre, owned_pre_dir = _try_consume_prerun()
    if not used_pre:
        from zmatch.pipeline import run_pipeline
        from zmatch.types import Config

        try:
            run_pipeline(Config.from_env())
        finally:
            if owned_pre_dir:
                shutil.rmtree(owned_pre_dir, ignore_errors=True)
    sys.stdout.flush()
    sys.stderr.flush()
    sleep_s = _post_sleep_s()
    if sleep_s > 0.0:
        time.sleep(sleep_s)
    if fast_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
