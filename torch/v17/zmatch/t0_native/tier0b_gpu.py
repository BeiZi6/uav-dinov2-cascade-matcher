"""GPU-batched Tier0b geometric verification kernels (NVRTC CUDA, PyTorch 2.6+ compatible).

Runs directly on GPU-resident decoded RGB ROIs from gjpeg_rgb_cuda (zero intermediate D2H):
  1. k_coarse_prep_rg + k_coarse_match_6scales:
     Exact _coarse_scale_angle_snap (6 scales x 5 angles, 26x26 ZNCC, blurry raw+HP mix).
  2. k_warp_pad152_batch + k_hp152_batch + k_snap_trans_grid25:
     Exact _snap_translation_homography & _snap_translation_hp (+/-12 px grid).
  3. k_pre_ecc_gate_batch:
     Exact pre-ECC low-cc rejection gate (discards rejects in VRAM before ECC/D2H).
  4. k_refine_sim2_ecc_batch:
     Exact 2-stage Gauss-Newton similarity ECC ((2.5, 10) bilinear + (0.0, 14) bicubic)
     with exact det in [0.82, 1.22] and <= 8.0 px corner drift validation.
  5. k_warp_rgb144_batch:
     Exact final 144x144x3 RGB warp + valid_mask fraction (only 62 KB D2H per survivor!).
"""
from __future__ import annotations

import ctypes
import math
import threading
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import torch

from .gpu_cache import is_high_vram
from .nvrtc_loader import compile_kernels, launch_kernel

_TIER0B_CUDA_SRC = r"""
typedef unsigned char u8;
typedef int i32;
typedef long long i64;

// Exact OpenCV CV_32F Gaussian weights
__constant__ float c_g5_045[5] = {
    0.00004392f, 0.07239322f, 0.85512573f, 0.07239322f, 0.00004392f
};

__constant__ float c_g7_070[7] = {
    0.00005852f, 0.00961893f, 0.20539965f, 0.56984580f, 0.20539965f, 0.00961893f, 0.00005852f
};

__constant__ float c_g11_120[11] = {
    0.00005647f, 0.00128524f, 0.01460695f, 0.08289783f, 0.23492715f,
    0.33245274f, 0.23492715f, 0.08289783f, 0.01460695f, 0.00128524f, 0.00005647f
};

__constant__ float c_g15_180[15] = {
    0.00011525f, 0.00085684f, 0.00467874f, 0.01876360f, 0.05526643f,
    0.11955430f, 0.18994482f, 0.22164004f, 0.18994482f, 0.11955430f,
    0.05526643f, 0.01876360f, 0.00467874f, 0.00085684f, 0.00011525f
};

__constant__ float c_g5_10[5] = {
    0.05448868f, 0.24420135f, 0.40261996f, 0.24420135f, 0.05448868f
};

__constant__ float c_g15_30[15] = {
    0.00884695f, 0.01821591f, 0.03356240f, 0.05533503f, 0.08163802f,
    0.10777793f, 0.12732458f, 0.13459834f, 0.12732458f, 0.10777793f,
    0.08163802f, 0.05533503f, 0.03356240f, 0.01821591f, 0.00884695f
};

__constant__ float c_g21_25[21] = {
    0.00005353f, 0.00024477f, 0.00095366f, 0.00316626f, 0.00895802f,
    0.02159690f, 0.04436938f, 0.07767626f, 0.11587936f, 0.14731154f,
    0.15958068f, 0.14731154f, 0.11587936f, 0.07767626f, 0.04436938f,
    0.02159690f, 0.00895802f, 0.00316626f, 0.00095366f, 0.00024477f,
    0.00005353f
};

__constant__ float c_sm6[6] = { 0.78f, 0.88f, 0.96f, 1.04f, 1.14f, 1.26f };
__constant__ float c_da5[5] = { -10.0f, -5.0f, 0.0f, 5.0f, 10.0f };

__device__ __forceinline__ int reflect101(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

__device__ __forceinline__ float rgb_to_gray_f(u8 r, u8 g, u8 b) {
    // OpenCV RGB2GRAY exact integer rounding then float32
    return (float)((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);
}

__device__ __forceinline__ float block_reduce_sum(float v, float* s_red) {
    int tid = threadIdx.x;
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float w = (tid < (blockDim.x >> 5)) ? s_red[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            w += __shfl_down_sync(0xffffffffu, w, off);
        }
        if (tid == 0) s_red[0] = w;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ bool inv3x3_d(const double* m, double* inv) {
    double a = m[0], b = m[1], c = m[2];
    double d = m[3], e = m[4], f = m[5];
    double g = m[6], h = m[7], i = m[8];
    double c00 = e * i - f * h;
    double c01 = -(d * i - f * g);
    double c02 = d * h - e * g;
    double det = a * c00 + b * c01 + c * c02;
    if (!isfinite(det) || fabs(det) < 1e-18) return false;
    double id = 1.0 / det;
    inv[0] = c00 * id;
    inv[1] = -(b * i - c * h) * id;
    inv[2] = (b * f - c * e) * id;
    inv[3] = c01 * id;
    inv[4] = (a * i - c * g) * id;
    inv[5] = -(a * f - c * d) * id;
    inv[6] = c02 * id;
    inv[7] = -(a * h - b * g) * id;
    inv[8] = (a * e - b * d) * id;
    return true;
}

__device__ __forceinline__ void mul3x3_d(const double* A, const double* B, double* C) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c]
                         + A[r * 3 + 1] * B[1 * 3 + c]
                         + A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

__device__ __forceinline__ float sample_bilinear_f(const float* img, int w, int h, float fx, float fy) {
    if (fx < 0.0f || fy < 0.0f || fx > (float)(w - 1) || fy > (float)(h - 1)) {
        if (fx < -0.5f || fy < -0.5f || fx > (float)w - 0.5f || fy > (float)h - 0.5f) return 0.0f;
    }
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float ax = fx - (float)x0;
    float ay = fy - (float)y0;
    auto at = [&](int x, int y) -> float {
        return (x >= 0 && x < w && y >= 0 && y < h) ? img[y * w + x] : 0.0f;
    };
    float v00 = at(x0, y0), v10 = at(x0 + 1, y0);
    float v01 = at(x0, y0 + 1), v11 = at(x0 + 1, y0 + 1);
    return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10) + ay * ((1.0f - ax) * v01 + ax * v11);
}

__device__ __forceinline__ void cubic_weights(float x, float* w) {
    // OpenCV INTER_CUBIC Catmull-Rom with A = -0.75f
    const float A = -0.75f;
    w[0] = ((A * (x + 1.0f) - 5.0f * A) * (x + 1.0f) + 8.0f * A) * (x + 1.0f) - 4.0f * A;
    w[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    float xm = 1.0f - x;
    w[2] = ((A + 2.0f) * xm - (A + 3.0f)) * xm * xm + 1.0f;
    w[3] = 1.0f - w[0] - w[1] - w[2];
}

__device__ __forceinline__ float sample_cubic_f(const float* img, int w, int h, float fx, float fy) {
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
    float wx[4], wy[4];
    cubic_weights(fx - (float)ix, wx);
    cubic_weights(fy - (float)iy, wy);
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -1; dy <= 2; ++dy) {
        int yy = iy + dy;
        float row_v = 0.0f;
        if (yy >= 0 && yy < h) {
            const float* rp = img + yy * w;
            #pragma unroll
            for (int dx = -1; dx <= 2; ++dx) {
                int xx = ix + dx;
                if (xx >= 0 && xx < w) row_v += wx[dx + 1] * rp[xx];
            }
        }
        acc += wy[dy + 1] * row_v;
    }
    return acc;
}

// ---------- Kernel 1: Prep 96x96 rotated gray ROI for coarse_scale_angle_snap ----------
extern "C" __global__ void k_coarse_prep_rg(
    const u8* __restrict__ rgbs,
    const i64* __restrict__ roi_off,
    const i32* __restrict__ roi_rw,
    const i32* __restrict__ roi_rh,
    const i32* __restrict__ p_roi_id,
    const float* __restrict__ p_cx_rel,
    const float* __restrict__ p_cy_rel,
    const float* __restrict__ p_sc,
    const float* __restrict__ p_ang,
    float* __restrict__ out_rg,
    i32* __restrict__ out_valid,
    i32* __restrict__ out_roi_side
) {
    int p = blockIdx.x;
    int tid = threadIdx.x;
    int r = p_roi_id[p];
    int rw = roi_rw[r];
    int rh = roi_rh[r];
    float cx = p_cx_rel[p];
    float cy = p_cy_rel[p];
    float sc = p_sc[p];
    float ang = p_ang[p];

    int k90 = ((int)lrintf(ang / 90.0f)) % 4;
    if (k90 < 0) k90 += 4;
    bool is_small = (sc < 80.0f);
    int half_roi = is_small ? max(16, (int)lrintf(0.85f * fmaxf(20.0f, sc))) : (int)lrintf(0.85f * fmaxf(96.0f, sc));
    int min_valid = is_small ? 12 : 32;
    int x0 = (int)lrintf(cx) - half_roi;
    int y0 = (int)lrintf(cy) - half_roi;
    int x1 = x0 + 2 * half_roi;
    int y1 = y0 + 2 * half_roi;
    int ix0 = max(0, x0), iy0 = max(0, y0);
    int ix1 = min(rw, x1), iy1 = min(rh, y1);
    int side = 2 * half_roi;
    if (tid == 0) {
        out_roi_side[p] = side;
        out_valid[p] = (ix1 - ix0 >= min_valid && iy1 - iy0 >= min_valid) ? 1 : 0;
    }
    if (ix1 - ix0 < min_valid || iy1 - iy0 < min_valid) return;

    const u8* rgb = rgbs + roi_off[r];
    float* dst = out_rg + (size_t)p * (96 * 96);
    int dst_s = (side > 96) ? 96 : side;
    float scale = (float)side / (float)dst_s;

    // Area-average (side -> dst_s) directly into rotated 96x96 buffer (if side <= 96, pad not used; dst_s stored)
    for (int idx = tid; idx < dst_s * dst_s; idx += blockDim.x) {
        int oy = idx / dst_s;
        int ox = idx - oy * dst_s;
        // Map rotated (ox, oy) back to unrotated (ux, uy) in [0..dst_s-1]
        int ux, uy;
        if (k90 == 0) { ux = ox; uy = oy; }
        else if (k90 == 1) { ux = dst_s - 1 - oy; uy = ox; } // ROTATE_90_CCW: dst(ox,oy) = src(dst_s-1-oy, ox) -> wait: check!
        // OpenCV ROTATE_90_COUNTERCLOCKWISE: dst[y, x] = src[x, W-1-y] -> src_x = dst_s - 1 - oy? Wait:
        // Let's verify: (row=y, col=x): dst[r, c] = src[c, W - 1 - r]!
        // So src_row (uy) = c (ox), src_col (ux) = W - 1 - r (dst_s - 1 - oy)! YES!
        else if (k90 == 2) { ux = dst_s - 1 - ox; uy = dst_s - 1 - oy; }
        else { ux = oy; uy = dst_s - 1 - ox; } // ROTATE_90_CW: dst[r, c] = src[H - 1 - c, r]

        float fx0 = (float)ux * scale;
        float fx1 = (float)(ux + 1) * scale;
        float fy0 = (float)uy * scale;
        float fy1 = (float)(uy + 1) * scale;
        int sx0 = (int)floorf(fx0);
        int sx1 = min(side, (int)ceilf(fx1));
        int sy0 = (int)floorf(fy0);
        int sy1 = min(side, (int)ceilf(fy1));

        float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, w_sum = 0.0f;
        for (int sy = sy0; sy < sy1; ++sy) {
            float wy = fminf(fy1, (float)(sy + 1)) - fmaxf(fy0, (float)sy);
            if (wy <= 0.0f) continue;
            int gy = y0 + sy;
            bool y_ok = (gy >= 0 && gy < rh);
            const u8* row_p = y_ok ? (rgb + (size_t)gy * rw * 3) : nullptr;
            for (int sx = sx0; sx < sx1; ++sx) {
                float wx = fminf(fx1, (float)(sx + 1)) - fmaxf(fx0, (float)sx);
                if (wx <= 0.0f) continue;
                float w = wx * wy;
                w_sum += w;
                int gx = x0 + sx;
                if (y_ok && gx >= 0 && gx < rw) {
                    const u8* px = row_p + gx * 3;
                    sum_r += w * (float)px[0];
                    sum_g += w * (float)px[1];
                    sum_b += w * (float)px[2];
                }
            }
        }
        float inv_w = (w_sum > 1e-6f) ? (1.0f / w_sum) : 0.0f;
        u8 rr = (u8)min(255, max(0, __float2int_rn(sum_r * inv_w)));
        u8 gg = (u8)min(255, max(0, __float2int_rn(sum_g * inv_w)));
        u8 bb = (u8)min(255, max(0, __float2int_rn(sum_b * inv_w)));
        dst[oy * dst_s + ox] = rgb_to_gray_f(rr, gg, bb);
    }
}

// ---------- Kernel 2: 6-scale x 5-angle coarse 26x26 ZNCC match ----------
// Grid = (6, P, 1), Block = (256, 1, 1)
extern "C" __global__ void k_coarse_match_6scales(
    const float* __restrict__ all_rg,
    const i32* __restrict__ p_valid,
    const i32* __restrict__ p_roi_side,
    const i32* __restrict__ p_qi,
    const float* __restrict__ p_sc,
    const float* __restrict__ q_tpl_hp,    // [Q, 5, 676] zero-mean unit-norm
    const float* __restrict__ q_tpl_raw,   // [Q, 5, 676] zero-mean unit-norm
    const i32* __restrict__ q_is_blurry,   // [Q]
    float* __restrict__ out_cc_z,          // [P, 6]
    i32* __restrict__ out_loc_z,           // [P, 6]
    float* __restrict__ out_cc_r5,         // [P, 6]
    i32* __restrict__ out_loc_r5,          // [P, 6]
    i32* __restrict__ out_da_r5,           // [P, 6]
    float* __restrict__ out_cc_all,        // [P, 6]
    i32* __restrict__ out_loc_all,         // [P, 6]
    i32* __restrict__ out_da_all,          // [P, 6]
    i32* __restrict__ out_s_arr            // [P, 6]
) {
    int s_idx = blockIdx.x;
    int p = blockIdx.y;
    int tid = threadIdx.x;
    int out_i = p * 6 + s_idx;

    if (p_valid[p] == 0) {
        if (tid == 0) {
            out_cc_z[out_i] = -2.0f; out_cc_r5[out_i] = -2.0f; out_cc_all[out_i] = -2.0f;
            out_s_arr[out_i] = 0;
        }
        return;
    }

    int side = p_roi_side[p];
    int src_s = (side > 96) ? 96 : side;
    float sc_in = p_sc[p];
    float sc_try = (sc_in < 80.0f)
        ? fmaxf(12.0f, sc_in * c_sm6[s_idx])
        : fmaxf(80.0f, fminf(600.0f, sc_in * c_sm6[s_idx]));
    int out_s = max(32, (int)lrintf((float)side * 32.0f / sc_try));
    if (out_s > 72) {
        if (tid == 0) {
            out_cc_z[out_i] = -2.0f; out_cc_r5[out_i] = -2.0f; out_cc_all[out_i] = -2.0f;
            out_s_arr[out_i] = 0;
        }
        return;
    }
    if (tid == 0) out_s_arr[out_i] = out_s;

    __shared__ float s_rs[72 * 72];
    __shared__ float s_rhp[72 * 72];
    const float* rg = all_rg + (size_t)p * (96 * 96);

    // 1) INTER_AREA downsample (or INTER_LINEAR upsample when out_s >= src_s) into s_rs
    float scale = (float)src_s / (float)out_s;
    if (out_s < src_s) {
        for (int idx = tid; idx < out_s * out_s; idx += blockDim.x) {
            int oy = idx / out_s;
            int ox = idx - oy * out_s;
            float fx0 = (float)ox * scale, fx1 = (float)(ox + 1) * scale;
            float fy0 = (float)oy * scale, fy1 = (float)(oy + 1) * scale;
            int sx0 = (int)floorf(fx0), sx1 = min(src_s, (int)ceilf(fx1));
            int sy0 = (int)floorf(fy0), sy1 = min(src_s, (int)ceilf(fy1));
            float acc = 0.0f, wsum = 0.0f;
            for (int sy = sy0; sy < sy1; ++sy) {
                float wy = fminf(fy1, (float)(sy + 1)) - fmaxf(fy0, (float)sy);
                for (int sx = sx0; sx < sx1; ++sx) {
                    float wx = fminf(fx1, (float)(sx + 1)) - fmaxf(fx0, (float)sx);
                    float w = wx * wy;
                    acc += w * rg[sy * src_s + sx];
                    wsum += w;
                }
            }
            s_rs[idx] = (wsum > 1e-6f) ? (acc / wsum) : 0.0f;
        }
    } else {
        for (int idx = tid; idx < out_s * out_s; idx += blockDim.x) {
            int oy = idx / out_s;
            int ox = idx - oy * out_s;
            float fx = fminf((float)(src_s - 1), fmaxf(0.0f, ((float)ox + 0.5f) * scale - 0.5f));
            float fy = fminf((float)(src_s - 1), fmaxf(0.0f, ((float)oy + 0.5f) * scale - 0.5f));
            s_rs[idx] = sample_bilinear_f(rg, src_s, src_s, fx, fy);
        }
    }
    __syncthreads();

    // 2) Separable 5x5 sigma=1.0 Gaussian blur (BORDER_REFLECT_101): s_rs -> s_rhp (temp) -> s_rhp (r_s - blur)
    for (int idx = tid; idx < out_s * out_s; idx += blockDim.x) {
        int y = idx / out_s;
        int x = idx - y * out_s;
        float acc = 0.0f;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) {
            acc += c_g5_10[k + 2] * s_rs[y * out_s + reflect101(x + k, out_s)];
        }
        s_rhp[idx] = acc;
    }
    __syncthreads();
    // Vertical pass into local -> write s_rhp = s_rs - blur (use s_rs read-only? Wait: can't overwrite s_rhp while reading!)
    // Store vertical blur in registers per thread? No, 256 threads each do ~19 pixels -> 20 floats in registers!
    float v_hp[22];
    int n_own = 0;
    for (int idx = tid; idx < out_s * out_s; idx += blockDim.x) {
        int y = idx / out_s;
        int x = idx - y * out_s;
        float acc = 0.0f;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) {
            acc += c_g5_10[k + 2] * s_rhp[reflect101(y + k, out_s) * out_s + x];
        }
        v_hp[n_own++] = s_rs[idx] - acc;
    }
    __syncthreads();
    int ki = 0;
    for (int idx = tid; idx < out_s * out_s; idx += blockDim.x) {
        s_rhp[idx] = v_hp[ki++];
    }
    __syncthreads();

    // 3) Evaluate all (out_s - 25)^2 positions against all 5 26x26 unit-norm templates!
    int qi = p_qi[p];
    int blurry = q_is_blurry[qi];
    const float* thp = q_tpl_hp + (size_t)qi * (5 * 676);
    const float* traw = q_tpl_raw + (size_t)qi * (5 * 676);
    int gdim = out_s - 25;
    int npos = gdim * gdim;

    float bz = -2.0f, br5 = -2.0f, ball = -2.0f;
    int lz = 0, lr5 = 0, lall = 0;
    int dar5 = 1, daall = 2;

    for (int pos = tid; pos < npos; pos += blockDim.x) {
        int py = pos / gdim;
        int px = pos - py * gdim;

        float sum_h = 0.0f, sq_h = 0.0f;
        float d_h[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float sum_r = 0.0f, sq_r = 0.0f;
        float d_r[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int dy = 0; dy < 26; ++dy) {
            int row_off = (py + dy) * out_s + px;
            int t_row = dy * 26;
            for (int dx = 0; dx < 26; ++dx) {
                float vh = s_rhp[row_off + dx];
                sum_h += vh;
                sq_h += vh * vh;
                int ti = t_row + dx;
                #pragma unroll
                for (int a = 0; a < 5; ++a) d_h[a] += vh * thp[a * 676 + ti];
                if (blurry) {
                    float vr = s_rs[row_off + dx];
                    sum_r += vr;
                    sq_r += vr * vr;
                    #pragma unroll
                    for (int a = 0; a < 5; ++a) d_r[a] += vr * traw[a * 676 + ti];
                }
            }
        }
        float var_h = sq_h - (sum_h * sum_h) * (1.0f / 676.0f);
        float inv_nh = (var_h > 1e-10f) ? rsqrtf(var_h) : 0.0f;
        float inv_nr = 0.0f;
        if (blurry) {
            float var_r = sq_r - (sum_r * sum_r) * (1.0f / 676.0f);
            inv_nr = (var_r > 1e-10f) ? rsqrtf(var_r) : 0.0f;
        }
        #pragma unroll
        for (int a = 0; a < 5; ++a) {
            float cc = d_h[a] * inv_nh;
            if (blurry) cc = 0.25f * cc + 0.75f * (d_r[a] * inv_nr);
            if (a == 2 && cc > bz) { bz = cc; lz = pos; }
            if ((a == 1 || a == 3) && cc > br5) { br5 = cc; lr5 = pos; dar5 = a; }
            if (cc > ball) { ball = cc; lall = pos; daall = a; }
        }
    }

    // Block reduce best across 256 threads
    __shared__ float s_v[256];
    __shared__ int s_l[256];
    __shared__ int s_a[256];

    auto reduce_best = [&](float v, int l, int a, float* ov, int* ol, int* oa) {
        s_v[tid] = v; s_l[tid] = l; s_a[tid] = a;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && s_v[tid + st] > s_v[tid]) {
                s_v[tid] = s_v[tid + st];
                s_l[tid] = s_l[tid + st];
                s_a[tid] = s_a[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            *ov = s_v[0];
            *ol = s_l[0];
            if (oa) *oa = s_a[0];
        }
        __syncthreads();
    };
    reduce_best(bz, lz, 2, out_cc_z + out_i, out_loc_z + out_i, nullptr);
    reduce_best(br5, lr5, dar5, out_cc_r5 + out_i, out_loc_r5 + out_i, out_da_r5 + out_i);
    reduce_best(ball, lall, daall, out_cc_all + out_i, out_loc_all + out_i, out_da_all + out_i);
}

// ---------- Kernel 3: Warp padded 152x152 gray (exact _warp_padded_gray, pad_px=12) ----------
extern "C" __global__ void k_warp_pad152_batch(
    const u8* __restrict__ rgbs,
    const i64* __restrict__ roi_off,
    const i32* __restrict__ roi_rw,
    const i32* __restrict__ roi_rh,
    const i32* __restrict__ k_roi_id,
    const double* __restrict__ k_H,     // [K, 9]
    const i32* __restrict__ k_skip,     // [K] optional: if 1, skip warping
    float* __restrict__ out_pad152,     // [K, 152*152]
    i32* __restrict__ out_ok            // [K]
) {
    int k = blockIdx.x;
    int tid = threadIdx.x;
    if (k_skip && k_skip[k] != 0) return;

    int r = k_roi_id[k];
    int rw = roi_rw[r];
    int rh = roi_rh[r];
    const u8* rgb = rgbs + roi_off[r];

    __shared__ double s_Hinv[9];
    __shared__ float s_sjac;
    __shared__ int s_ok;
    if (tid == 0) {
        double H_out[9];
        const double* H = k_H + k * 9;
        // T_pad (pad=12) @ H
        H_out[0] = H[0] + 12.0 * H[6]; H_out[1] = H[1] + 12.0 * H[7]; H_out[2] = H[2] + 12.0 * H[8];
        H_out[3] = H[3] + 12.0 * H[6]; H_out[4] = H[4] + 12.0 * H[7]; H_out[5] = H[5] + 12.0 * H[8];
        H_out[6] = H[6];               H_out[7] = H[7];               H_out[8] = H[8];
        s_ok = inv3x3_d(H_out, s_Hinv) ? 1 : 0;
        if (s_ok) {
            auto map_pt = [&](double u, double v, double& ox, double& oy) {
                double w = s_Hinv[6] * u + s_Hinv[7] * v + s_Hinv[8];
                ox = (s_Hinv[0] * u + s_Hinv[1] * v + s_Hinv[2]) / w;
                oy = (s_Hinv[3] * u + s_Hinv[4] * v + s_Hinv[5]) / w;
            };
            double x0, y0, x1, y1, x3, y3;
            map_pt(0.0, 0.0, x0, y0);
            map_pt(151.0, 0.0, x1, y1);
            map_pt(0.0, 151.0, x3, y3);
            double eu = hypot(x1 - x0, y1 - y0);
            double ev = hypot(x3 - x0, y3 - y0);
            s_sjac = (float)(0.5 * (eu + ev) / 152.0);
            if (!isfinite(s_sjac) || s_sjac <= 0.0f) s_ok = 0;
        }
        out_ok[k] = s_ok;
    }
    __syncthreads();
    if (!s_ok) return;

    float* dst = out_pad152 + (size_t)k * (152 * 152);
    float sjac = s_sjac;
    int box_r = (sjac > 1.65f) ? max(1, (int)floorf(0.5f * sjac)) : 0;

    for (int idx = tid; idx < 152 * 152; idx += blockDim.x) {
        int oy = idx / 152;
        int ox = idx - oy * 152;
        double denom = s_Hinv[6] * ox + s_Hinv[7] * oy + s_Hinv[8];
        float fx = (float)((s_Hinv[0] * ox + s_Hinv[1] * oy + s_Hinv[2]) / denom);
        float fy = (float)((s_Hinv[3] * ox + s_Hinv[4] * oy + s_Hinv[5]) / denom);

        if (box_r > 0) {
            // Fast anti-aliased box average matching INTER_AREA downscale (s_jac > 1.65)
            float half_b = 0.5f * (sjac / 1.20f);
            int ix0 = (int)floorf(fx - half_b + 0.5f);
            int ix1 = (int)ceilf(fx + half_b + 0.5f);
            int iy0 = (int)floorf(fy - half_b + 0.5f);
            int iy1 = (int)ceilf(fy + half_b + 0.5f);
            if (ix1 <= ix0) ix1 = ix0 + 1;
            if (iy1 <= iy0) iy1 = iy0 + 1;
            float acc = 0.0f;
            int cnt = 0;
            for (int sy = iy0; sy < iy1; ++sy) {
                if (sy < 0 || sy >= rh) { cnt += (ix1 - ix0); continue; }
                const u8* rp = rgb + (size_t)sy * rw * 3;
                for (int sx = ix0; sx < ix1; ++sx) {
                    cnt++;
                    if (sx >= 0 && sx < rw) {
                        const u8* px = rp + sx * 3;
                        acc += rgb_to_gray_f(px[0], px[1], px[2]);
                    }
                }
            }
            dst[idx] = (cnt > 0) ? (acc / (float)cnt) : 0.0f;
        } else {
            int ix = (int)floorf(fx);
            int iy = (int)floorf(fy);
            float ax = fx - (float)ix;
            float ay = fy - (float)iy;
            auto get_g = [&](int x, int y) -> float {
                if (x < 0 || x >= rw || y < 0 || y >= rh) return 0.0f;
                const u8* px = rgb + ((size_t)y * rw + x) * 3;
                return rgb_to_gray_f(px[0], px[1], px[2]);
            };
            float v00 = get_g(ix, iy), v10 = get_g(ix + 1, iy);
            float v01 = get_g(ix, iy + 1), v11 = get_g(ix + 1, iy + 1);
            dst[idx] = (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10) + ay * ((1.0f - ax) * v01 + ax * v11);
        }
    }
}

// ---------- Kernel 4: Separable 15x15 sigma=3.0 high-pass on [K, 152, 152] ----------
extern "C" __global__ void k_hp152_batch(
    const float* __restrict__ in_pad152,
    const i32* __restrict__ k_ok,
    float* __restrict__ tmp_152,
    float* __restrict__ out_hp152
) {
    int k = blockIdx.x;
    int tid = threadIdx.x;
    if (k_ok[k] == 0) return;
    const float* src = in_pad152 + (size_t)k * (152 * 152);
    float* tmp = tmp_152 + (size_t)k * (152 * 152);
    float* dst = out_hp152 + (size_t)k * (152 * 152);

    for (int idx = tid; idx < 152 * 152; idx += blockDim.x) {
        int y = idx / 152, x = idx - y * 152;
        float acc = 0.0f;
        #pragma unroll
        for (int t = -7; t <= 7; ++t) {
            acc += c_g15_30[t + 7] * src[y * 152 + reflect101(x + t, 152)];
        }
        tmp[idx] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 152 * 152; idx += blockDim.x) {
        int y = idx / 152, x = idx - y * 152;
        float acc = 0.0f;
        #pragma unroll
        for (int t = -7; t <= 7; ++t) {
            acc += c_g15_30[t + 7] * tmp[reflect101(y + t, 152) * 152 + x];
        }
        dst[idx] = src[idx] - acc;
    }
}

// ---------- Kernel 5: 25x25 translation snap ZNCC scores (Grid=(25, K, 1), Block=(256, 1, 1)) ----------
// Block (ry, k) evaluates all 25 dx shifts for row dy = ry - 12!
extern "C" __global__ void k_snap_trans_grid25(
    const float* __restrict__ pad152,      // [K, 152*152]
    const i32* __restrict__ k_ok,
    const i32* __restrict__ k_qi,
    const i32* __restrict__ k_skip,        // optional: if 1, skip
    const float* __restrict__ q_tpl_u,     // [Q, 112*112] zero-mean unit-norm
    const i32* __restrict__ q_tpl_ok,      // [Q]
    float* __restrict__ out_scores         // [K, 25*25]
) {
    int ry = blockIdx.x;  // 0..24 (y offset in [8..32])
    int k = blockIdx.y;
    int tid = threadIdx.x;
    if (k_ok[k] == 0 || (k_skip && k_skip[k] != 0)) {
        if (tid < 25) out_scores[k * 625 + ry * 25 + tid] = -2.0f;
        return;
    }
    int qi = k_qi[k];
    if (q_tpl_ok[qi] == 0) {
        if (tid < 25) out_scores[k * 625 + ry * 25 + tid] = -2.0f;
        return;
    }
    const float* img = pad152 + (size_t)k * (152 * 152);
    const float* tpl = q_tpl_u + (size_t)qi * (112 * 112);

    // Parallel over 112*112 pixels across 256 threads for each of the 25 rx shifts?
    // Even better: each of 25 rx shifts reduces across 256 threads? 25 reductions of 49 px/thread = super fast & coalesced!
    __shared__ float s_red[32];
    int y0 = 8 + ry;
    for (int rx = 0; rx < 25; ++rx) {
        int x0 = 8 + rx;
        float s1 = 0.0f, s2 = 0.0f, sd = 0.0f;
        for (int idx = tid; idx < 112 * 112; idx += blockDim.x) {
            int dy = idx / 112;
            int dx = idx - dy * 112;
            float v = img[(y0 + dy) * 152 + (x0 + dx)];
            s1 += v;
            s2 += v * v;
            sd += v * tpl[idx];
        }
        float tot_s1 = block_reduce_sum(s1, s_red);
        float tot_s2 = block_reduce_sum(s2, s_red);
        float tot_sd = block_reduce_sum(sd, s_red);
        if (tid == 0) {
            float var = tot_s2 - (tot_s1 * tot_s1) * (1.0f / 12544.0f);
            float cc = (var > 1e-8f) ? (tot_sd * rsqrtf(var)) : 0.0f;
            out_scores[k * 625 + ry * 25 + rx] = cc;
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_apply_snap_trans(
    const float* __restrict__ scores,      // [K, 625]
    const i32* __restrict__ k_ok,
    const i32* __restrict__ k_skip,
    float min_cc,
    double* __restrict__ k_H,              // [K, 9] updated in-place
    i32* __restrict__ out_snapped          // [K]
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    // Grid = ((K + 63)/64, 1, 1), block = (64, 1, 1) -> pass K!
    // Wait: launch (K, 1, 1), block (1, 1, 1) for simplicity (K <= 512)
    k = blockIdx.x;
    if (k_ok[k] == 0 || (k_skip && k_skip[k] != 0)) {
        if (out_snapped) out_snapped[k] = 0;
        return;
    }
    const float* sc = scores + k * 625;
    float zero_v = sc[12 * 25 + 12];
    float best_v = -2.0f;
    int best_i = 12 * 25 + 12;
    for (int i = 0; i < 625; ++i) {
        if (sc[i] > best_v) { best_v = sc[i]; best_i = i; }
    }
    int dy = (best_i / 25) - 12;
    int dx = (best_i % 25) - 12;
    if (isfinite(best_v) && best_v >= min_cc && best_v > zero_v + 0.02f && (dx != 0 || dy != 0)) {
        double* H = k_H + k * 9;
        // T_snap @ H: row 0 -= dx * row 2; row 1 -= dy * row 2
        H[0] -= (double)dx * H[6]; H[1] -= (double)dx * H[7]; H[2] -= (double)dx * H[8];
        H[3] -= (double)dy * H[6]; H[4] -= (double)dy * H[7]; H[5] -= (double)dy * H[8];
        if (out_snapped) out_snapped[k] = 1;
    } else {
        if (out_snapped) out_snapped[k] = 0;
    }
}

// ---------- Kernel 6: Pre-ECC gate + 2-stage Gauss-Newton _refine_sim2_ecc + final 144x144 RGB warp ----------
// Scratch per pair in d_ws:
//   roi_g   : 256 * 256 = 65536 floats  (downscaled anti-aliased gray ROI for ECC!)
//   w144    : 144 * 144 = 20736 floats
//   tmp144  : 144 * 144 = 20736 floats
//   whp144  : 144 * 144 = 20736 floats
// Total WS_STRIDE = 128000 floats (~512 KB/pair -> 64 MB for K=128)
static const int WS_STRIDE = 128000;
static const int MAX_ROIG = 256;

extern "C" __global__ void k_ecc_and_warp144_batch(
    const u8* __restrict__ rgbs,
    const i64* __restrict__ roi_off,
    const i32* __restrict__ roi_rw,
    const i32* __restrict__ roi_rh,
    const i32* __restrict__ k_roi_id,
    const i32* __restrict__ k_qi,
    const float* __restrict__ k_best_cc,
    const i32* __restrict__ k_has_direct,
    const float* __restrict__ q_g,         // [Q, 128*128]
    const float* __restrict__ q_hp,        // [Q, 128*128]
    const float* __restrict__ q_Tu0,       // [Q, 12544]
    const float* __restrict__ q_HJ0,       // [Q, 4*12544]
    const i32* __restrict__ q_ok0,         // [Q]
    const float* __restrict__ q_Tu25,      // [Q, 12544]
    const float* __restrict__ q_HJ25,      // [Q, 4*12544]
    const i32* __restrict__ q_ok25,        // [Q]
    int ecc_mode,                          // 0=default, 1=v36, 2=safe
    double* __restrict__ k_H,              // [K, 9] in: H_init_ecc, out: H_refined
    double* __restrict__ k_H_init_out,     // [K, 9] saves H_init_ecc before ECC
    float* __restrict__ ws_buf,            // [K, WS_STRIDE]
    u8* __restrict__ out_w144,             // [K, 144*144*3]
    float* __restrict__ out_v128,          // [K]
    i32* __restrict__ out_alive,           // [K] 1=survived, 0=rejected
    float* __restrict__ out_hp0,           // [K]
    float* __restrict__ out_zncc,          // [K]
    i32* __restrict__ out_need_blur2       // [K] 1=needs blur2 2nd ECC pass
) {
    int k = blockIdx.x;
    int tid = threadIdx.x;
    int r = k_roi_id[k];
    int rw = roi_rw[r];
    int rh = roi_rh[r];
    int qi = k_qi[k];
    const u8* rgb = rgbs + roi_off[r];

    float* ws = ws_buf + (size_t)k * WS_STRIDE;
    float* roi_g = ws;
    float* w144 = ws + 65536;
    float* tmp144 = w144 + 20736;
    float* whp144 = tmp144 + 20736;

    __shared__ double s_H_init[9];
    __shared__ double s_H_cur[9];
    __shared__ double s_H_best[9];
    __shared__ double s_Tshift[9];
    __shared__ double s_Hroi_inv[9];
    __shared__ float s_red[32];
    __shared__ int s_x0, s_y0, s_x1, s_y1, s_nw, s_nh, s_ok, s_break;
    __shared__ float s_sjac, s_best_cc;
    __shared__ int s_no_imp;

    if (tid < 9) {
        s_H_init[tid] = k_H[k * 9 + tid];
        s_H_cur[tid] = s_H_init[tid];
        k_H_init_out[k * 9 + tid] = s_H_init[tid];
    }
    if (tid == 0) {
        s_ok = 1;
        out_alive[k] = 1;
        out_v128[k] = 0.0f;
        out_hp0[k] = 0.0f;
        out_zncc[k] = 0.0f;
        out_need_blur2[k] = 0;
    }
    __syncthreads();

    // ---- 1) Pre-ECC gate (matches cpu_verify.py lines 1660-1680) ----
    bool v36_g = (ecc_mode >= 1);
    float gate_thr = v36_g ? 0.48f : 0.54f;
    if (k_best_cc[k] < gate_thr && k_has_direct[k] == 0) {
        if (tid == 0) {
            double Hinv[9];
            s_ok = inv3x3_d(s_H_cur, Hinv) ? 1 : 0;
            if (s_ok) {
                for (int i = 0; i < 9; ++i) s_Hroi_inv[i] = Hinv[i];
                auto mp = [&](double u, double v, double& ox, double& oy) {
                    double w = Hinv[6]*u + Hinv[7]*v + Hinv[8];
                    ox = (Hinv[0]*u + Hinv[1]*v + Hinv[2]) / w;
                    oy = (Hinv[3]*u + Hinv[4]*v + Hinv[5]) / w;
                };
                double c0x, c0y, c1x, c1y, c3x, c3y;
                mp(0,0,c0x,c0y); mp(127,0,c1x,c1y); mp(0,127,c3x,c3y);
                s_sjac = (float)(0.5 * (hypot(c1x-c0x,c1y-c0y) + hypot(c3x-c0x,c3y-c0y)) / 128.0);
            }
        }
        __syncthreads();
        if (!s_ok) { if (tid == 0) out_alive[k] = 0; return; }

        int valid_cnt = 0;
        float sjac_p = s_sjac;
        float sig_p = (sjac_p > 1.25f) ? (0.44f * sqrtf(fmaxf(0.0f, sjac_p * sjac_p - 1.0f))) : 0.0f;
        int rad_p = (sig_p >= 0.25f) ? min(5, max(1, (int)ceilf(sig_p * 2.5f))) : 0;
        float inv2s2 = (sig_p >= 0.25f) ? (-0.5f / (sig_p * sig_p)) : 0.0f;

        for (int idx = tid; idx < 128 * 128; idx += blockDim.x) {
            int oy = idx >> 7, ox = idx & 127;
            double d = s_Hroi_inv[6]*ox + s_Hroi_inv[7]*oy + s_Hroi_inv[8];
            float fx = (float)((s_Hroi_inv[0]*ox + s_Hroi_inv[1]*oy + s_Hroi_inv[2]) / d);
            float fy = (float)((s_Hroi_inv[3]*ox + s_Hroi_inv[4]*oy + s_Hroi_inv[5]) / d);
            int ixn = (int)lrintf(fx), iyn = (int)lrintf(fy);
            if (ixn >= 0 && ixn < rw && iyn >= 0 && iyn < rh) valid_cnt++;

            if (rad_p > 0) {
                int icx = (int)floorf(fx + 0.5f), icy = (int)floorf(fy + 0.5f);
                float gwx[11], gwy[11];
                float swx = 0.0f, swy = 0.0f;
                for (int d_i = -rad_p; d_i <= rad_p; ++d_i) {
                    float dx_f = (float)(icx + d_i) - fx;
                    float dy_f = (float)(icy + d_i) - fy;
                    float vx = expf(dx_f * dx_f * inv2s2);
                    float vy = expf(dy_f * dy_f * inv2s2);
                    gwx[d_i + rad_p] = vx; swx += vx;
                    gwy[d_i + rad_p] = vy; swy += vy;
                }
                float inv_sw = (swx * swy > 1e-6f) ? (1.0f / (swx * swy)) : 0.0f;
                float acc = 0.0f;
                for (int dy = -rad_p; dy <= rad_p; ++dy) {
                    int sy = icy + dy;
                    if (sy < 0 || sy >= rh) continue;
                    const u8* rp = rgb + (size_t)sy * rw * 3;
                    float row_acc = 0.0f;
                    for (int dx = -rad_p; dx <= rad_p; ++dx) {
                        int sx = icx + dx;
                        if (sx >= 0 && sx < rw) {
                            const u8* px = rp + sx * 3;
                            row_acc += gwx[dx + rad_p] * rgb_to_gray_f(px[0], px[1], px[2]);
                        }
                    }
                    acc += gwy[dy + rad_p] * row_acc;
                }
                w144[idx] = acc * inv_sw;
            } else {
                int ix = (int)floorf(fx), iy = (int)floorf(fy);
                float ax = fx - (float)ix, ay = fy - (float)iy;
                auto gg = [&](int x, int y) -> float {
                    if (x < 0 || x >= rw || y < 0 || y >= rh) return 0.0f;
                    const u8* px = rgb + ((size_t)y * rw + x) * 3;
                    return rgb_to_gray_f(px[0], px[1], px[2]);
                };
                w144[idx] = (1.0f-ay)*((1.0f-ax)*gg(ix,iy) + ax*gg(ix+1,iy))
                          + ay*((1.0f-ax)*gg(ix,iy+1) + ax*gg(ix+1,iy+1));
            }
        }
        float v_pre = block_reduce_sum((float)valid_cnt, s_red) * (1.0f / 16384.0f);
        if (v_pre < 0.45f) {
            if (tid == 0) out_alive[k] = 0;
            return;
        }
        // HP on 128x128
        for (int idx = tid; idx < 128 * 128; idx += blockDim.x) {
            int y = idx >> 7, x = idx & 127;
            float acc = 0.0f;
            #pragma unroll
            for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * w144[y * 128 + reflect101(x + t, 128)];
            tmp144[idx] = acc;
        }
        __syncthreads();
        for (int idx = tid; idx < 128 * 128; idx += blockDim.x) {
            int y = idx >> 7, x = idx & 127;
            float acc = 0.0f;
            #pragma unroll
            for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * tmp144[reflect101(y + t, 128) * 128 + x];
            whp144[idx] = w144[idx] - acc;
        }
        __syncthreads();

        // Compute cc_hp and cc_g on [6:122, 6:122] (116*116 = 13456)
        const float* qg_p = q_g + (size_t)qi * 16384;
        const float* qhp_p = q_hp + (size_t)qi * 16384;
        float sh_a = 0, sh_b = 0, sg_a = 0, sg_b = 0;
        for (int idx = tid; idx < 116 * 116; idx += blockDim.x) {
            int y = 6 + (idx / 116), x = 6 + (idx % 116);
            int p_i = y * 128 + x;
            sh_a += qhp_p[p_i]; sh_b += whp144[p_i];
            sg_a += qg_p[p_i];  sg_b += w144[p_i];
        }
        float mh_a = block_reduce_sum(sh_a, s_red) * (1.0f / 13456.0f);
        float mh_b = block_reduce_sum(sh_b, s_red) * (1.0f / 13456.0f);
        float mg_a = block_reduce_sum(sg_a, s_red) * (1.0f / 13456.0f);
        float mg_b = block_reduce_sum(sg_b, s_red) * (1.0f / 13456.0f);

        float dha2 = 0, dhb2 = 0, dhab = 0, dga2 = 0, dgb2 = 0, dgab = 0;
        for (int idx = tid; idx < 116 * 116; idx += blockDim.x) {
            int y = 6 + (idx / 116), x = 6 + (idx % 116);
            int p_i = y * 128 + x;
            float ha = qhp_p[p_i] - mh_a, hb = whp144[p_i] - mh_b;
            dha2 += ha * ha; dhb2 += hb * hb; dhab += ha * hb;
            float ga = qg_p[p_i] - mg_a, gb = w144[p_i] - mg_b;
            dga2 += ga * ga; dgb2 += gb * gb; dgab += ga * gb;
        }
        float nh = sqrtf(block_reduce_sum(dha2, s_red) * block_reduce_sum(dhb2, s_red));
        float cc_hp = (nh > 1e-6f) ? (block_reduce_sum(dhab, s_red) / nh) : 0.0f;
        float ng = sqrtf(block_reduce_sum(dga2, s_red) * block_reduce_sum(dgb2, s_red));
        float cc_g = (ng > 1e-6f) ? (block_reduce_sum(dgab, s_red) / ng) : 0.0f;
        if (cc_hp < (v36_g ? 0.22f : 0.25f) && cc_g < (v36_g ? 0.42f : 0.46f)) {
            if (tid == 0) out_alive[k] = 0;
            return;
        }
    }

    // ---- 2) Prepare anti-aliased roi_g for _refine_sim2_ecc (<= 256x256) ----
    if (tid == 0) {
        double H_pad[9], H_inv0[9];
        H_pad[0] = s_H_cur[0] + 8.0 * s_H_cur[6]; H_pad[1] = s_H_cur[1] + 8.0 * s_H_cur[7]; H_pad[2] = s_H_cur[2] + 8.0 * s_H_cur[8];
        H_pad[3] = s_H_cur[3] + 8.0 * s_H_cur[6]; H_pad[4] = s_H_cur[4] + 8.0 * s_H_cur[7]; H_pad[5] = s_H_cur[5] + 8.0 * s_H_cur[8];
        H_pad[6] = s_H_cur[6];                    H_pad[7] = s_H_cur[7];                    H_pad[8] = s_H_cur[8];
        s_ok = inv3x3_d(H_pad, H_inv0) ? 1 : 0;
        if (s_ok) {
            double gx[4], gy[4];
            double us[4] = {0.0, 143.0, 143.0, 0.0};
            double vs[4] = {0.0, 0.0, 143.0, 143.0};
            double mnx = 1e30, mny = 1e30, mxx = -1e30, mxy = -1e30;
            for (int c = 0; c < 4; ++c) {
                double w = H_inv0[6]*us[c] + H_inv0[7]*vs[c] + H_inv0[8];
                gx[c] = (H_inv0[0]*us[c] + H_inv0[1]*vs[c] + H_inv0[2]) / w;
                gy[c] = (H_inv0[3]*us[c] + H_inv0[4]*vs[c] + H_inv0[5]) / w;
                if (!isfinite(gx[c]) || !isfinite(gy[c])) s_ok = 0;
                mnx = fmin(mnx, gx[c]); mny = fmin(mny, gy[c]);
                mxx = fmax(mxx, gx[c]); mxy = fmax(mxy, gy[c]);
            }
            double eu = hypot(gx[1]-gx[0], gy[1]-gy[0]);
            double ev = hypot(gx[3]-gx[0], gy[3]-gy[0]);
            s_sjac = (float)(0.5 * (eu + ev) / 144.0);
            if (!(s_sjac >= 0.2f && s_sjac <= 12.0f)) s_ok = 0;
            int pad = max(20, (int)lrintf(14.0f * fmaxf(1.0f, s_sjac)));
            s_x0 = max(0, (int)floor(mnx) - pad);
            s_y0 = max(0, (int)floor(mny) - pad);
            s_x1 = min(rw, (int)ceil(mxx) + pad);
            s_y1 = min(rh, (int)ceil(mxy) + pad);
            if (s_x1 <= s_x0 + 8 || s_y1 <= s_y0 + 8) s_ok = 0;
            if (s_ok) {
                int bw = s_x1 - s_x0, bh = s_y1 - s_y0;
                bool v36_ecc = (ecc_mode == 1);
                float ds_p = 1.0f;
                if (s_sjac > (v36_ecc ? 6.5f : 1.80f)) {
                    ds_p = ((v36_ecc || s_sjac > 6.5f) ? 1.05f : 1.25f) / s_sjac;
                }
                int nw = max(16, (int)lrintf((float)bw * ds_p));
                int nh = max(16, (int)lrintf((float)bh * ds_p));
                if (nw > MAX_ROIG || nh > MAX_ROIG) {
                    float cap = (float)MAX_ROIG / (float)max(nw, nh);
                    nw = max(16, (int)floorf((float)nw * cap));
                    nh = max(16, (int)floorf((float)nh * cap));
                }
                s_nw = nw; s_nh = nh;
                double sx = (double)bw / (double)nw;
                double sy = (double)bh / (double)nh;
                s_Tshift[0] = sx;  s_Tshift[1] = 0.0; s_Tshift[2] = (double)s_x0 + 0.5 * sx - 0.5;
                s_Tshift[3] = 0.0; s_Tshift[4] = sy;  s_Tshift[5] = (double)s_y0 + 0.5 * sy - 0.5;
                s_Tshift[6] = 0.0; s_Tshift[7] = 0.0; s_Tshift[8] = 1.0;
            }
        }
    }
    __syncthreads();

    if (s_ok) {
        int x0 = s_x0, y0 = s_y0, bw = s_x1 - s_x0, bh = s_y1 - s_y0;
        int nw = s_nw, nh = s_nh;
        float scx = (float)bw / (float)nw;
        float scy = (float)bh / (float)nh;
        bool need_area = (nw < bw || nh < bh);

        for (int idx = tid; idx < nw * nh; idx += blockDim.x) {
            int oy = idx / nw, ox = idx - oy * nw;
            if (need_area) {
                float fx0 = (float)ox * scx, fx1 = (float)(ox + 1) * scx;
                float fy0 = (float)oy * scy, fy1 = (float)(oy + 1) * scy;
                int sx0 = (int)floorf(fx0), sx1 = min(bw, (int)ceilf(fx1));
                int sy0 = (int)floorf(fy0), sy1 = min(bh, (int)ceilf(fy1));
                float acc = 0.0f, wsum = 0.0f;
                for (int sy = sy0; sy < sy1; ++sy) {
                    float wy = fminf(fy1, (float)(sy + 1)) - fmaxf(fy0, (float)sy);
                    const u8* rp = rgb + (size_t)(y0 + sy) * rw * 3;
                    for (int sx = sx0; sx < sx1; ++sx) {
                        float wx = fminf(fx1, (float)(sx + 1)) - fmaxf(fx0, (float)sx);
                        float w = wx * wy;
                        const u8* px = rp + (x0 + sx) * 3;
                        acc += w * rgb_to_gray_f(px[0], px[1], px[2]);
                        wsum += w;
                    }
                }
                roi_g[idx] = (wsum > 1e-6f) ? (acc / wsum) : 0.0f;
            } else {
                const u8* px = rgb + ((size_t)(y0 + oy) * rw + (x0 + ox)) * 3;
                roi_g[idx] = rgb_to_gray_f(px[0], px[1], px[2]);
            }
        }
        __syncthreads();

        // If 1.25 < s_jac <= 1.80 (not downscaled), apply Gaussian blur in-place via w144? Wait: nw*nh could be > 20736!
        // When not downscaled and 1.25 < s_jac <= 1.80, sigma = 0.44 * sqrt(s_jac^2 - 1) <= 0.66 -> tiny 5-tap blur!
        if (!need_area && s_sjac > 1.25f) {
            float sig = 0.44f * sqrtf(fmaxf(0.0f, s_sjac * s_sjac - 1.0f));
            if (sig >= 0.25f) {
                int rad = min(4, max(1, (int)lrintf(sig * 3.0f)));
                float gw[9];
                float gsum = 0.0f;
                for (int t = -rad; t <= rad; ++t) {
                    gw[t + rad] = expf(-0.5f * (float)(t * t) / (sig * sig));
                    gsum += gw[t + rad];
                }
                for (int t = 0; t <= 2 * rad; ++t) gw[t] /= gsum;
                // Use whp144/tmp144+w144 combined (62K floats) only if nw*nh <= 62208 (always true since max 256*256=65536 -> use w144..end = 62208)
                if (nw * nh <= 62208) {
                    float* tmp_b = w144;
                    for (int idx = tid; idx < nw * nh; idx += blockDim.x) {
                        int y = idx / nw, x = idx - y * nw;
                        float acc = 0.0f;
                        for (int t = -rad; t <= rad; ++t) acc += gw[t + rad] * roi_g[y * nw + reflect101(x + t, nw)];
                        tmp_b[idx] = acc;
                    }
                    __syncthreads();
                    for (int idx = tid; idx < nw * nh; idx += blockDim.x) {
                        int y = idx / nw, x = idx - y * nw;
                        float acc = 0.0f;
                        for (int t = -rad; t <= rad; ++t) acc += gw[t + rad] * tmp_b[reflect101(y + t, nh) * nw + x];
                        roi_g[idx] = acc;
                    }
                    __syncthreads();
                }
            }
        }

        // ---- 3) 2-Stage Gauss-Newton Sim2 ECC: stage 0 (sig=2.5, 10 iters, linear) -> stage 1 (sig=0.0, 14 iters, cubic) ----
        bool v36_ecc = (ecc_mode == 1);
        float tol_xy = v36_ecc ? 1e-3f : ((ecc_mode == 2) ? 0.01f : 0.02f);
        float tol_sr = v36_ecc ? 1e-4f : ((ecc_mode == 2) ? 3e-4f : 5e-4f);

        for (int stg = 0; stg < 2; ++stg) {
            bool is_blur = (stg == 0);
            if (is_blur ? (q_ok25[qi] == 0) : (q_ok0[qi] == 0)) continue;
            const float* Tu = is_blur ? (q_Tu25 + (size_t)qi * 12544) : (q_Tu0 + (size_t)qi * 12544);
            const float* HJ = is_blur ? (q_HJ25 + (size_t)qi * 50176) : (q_HJ0 + (size_t)qi * 50176);
            int n_it = is_blur ? 10 : 14;
            bool use_cubic = (v36_ecc || !is_blur);

            if (tid == 0) {
                s_best_cc = -9.0f;
                s_no_imp = 0;
                s_break = 0;
            }
            if (tid < 9) s_H_best[tid] = s_H_cur[tid];
            __syncthreads();

            for (int it_k = 0; it_k < n_it; ++it_k) {
                if (tid == 0) {
                    double Hp[9], Hroi[9];
                    Hp[0] = s_H_cur[0] + 8.0*s_H_cur[6]; Hp[1] = s_H_cur[1] + 8.0*s_H_cur[7]; Hp[2] = s_H_cur[2] + 8.0*s_H_cur[8];
                    Hp[3] = s_H_cur[3] + 8.0*s_H_cur[6]; Hp[4] = s_H_cur[4] + 8.0*s_H_cur[7]; Hp[5] = s_H_cur[5] + 8.0*s_H_cur[8];
                    Hp[6] = s_H_cur[6];                  Hp[7] = s_H_cur[7];                  Hp[8] = s_H_cur[8];
                    mul3x3_d(Hp, s_Tshift, Hroi);
                    if (!inv3x3_d(Hroi, s_Hroi_inv)) s_break = 1;
                }
                __syncthreads();
                if (s_break) break;

                // Warp 144x144
                for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
                    int oy = idx / 144, ox = idx - oy * 144;
                    double d = s_Hroi_inv[6]*ox + s_Hroi_inv[7]*oy + s_Hroi_inv[8];
                    float fx = (float)((s_Hroi_inv[0]*ox + s_Hroi_inv[1]*oy + s_Hroi_inv[2]) / d);
                    float fy = (float)((s_Hroi_inv[3]*ox + s_Hroi_inv[4]*oy + s_Hroi_inv[5]) / d);
                    w144[idx] = use_cubic ? sample_cubic_f(roi_g, nw, nh, fx, fy) : sample_bilinear_f(roi_g, nw, nh, fx, fy);
                }
                __syncthreads();

                // 15x15 sigma=3.0 HP -> whp144
                for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
                    int y = idx / 144, x = idx - y * 144;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * w144[y * 144 + reflect101(x + t, 144)];
                    tmp144[idx] = acc;
                }
                __syncthreads();
                for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
                    int y = idx / 144, x = idx - y * 144;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * tmp144[reflect101(y + t, 144) * 144 + x];
                    whp144[idx] = w144[idx] - acc;
                }
                __syncthreads();

                // Stage 0: 21x21 sigma=2.5 blur on whp144
                if (is_blur) {
                    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
                        int y = idx / 144, x = idx - y * 144;
                        float acc = 0.0f;
                        #pragma unroll
                        for (int t = -10; t <= 10; ++t) acc += c_g21_25[t + 10] * whp144[y * 144 + reflect101(x + t, 144)];
                        tmp144[idx] = acc;
                    }
                    __syncthreads();
                    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
                        int y = idx / 144, x = idx - y * 144;
                        float acc = 0.0f;
                        #pragma unroll
                        for (int t = -10; t <= 10; ++t) acc += c_g21_25[t + 10] * tmp144[reflect101(y + t, 144) * 144 + x];
                        whp144[idx] = acc;
                    }
                    __syncthreads();
                }

                // Mean & norm & dot on inner [16:128, 16:128] (112*112 = 12544)
                float s1 = 0.0f;
                for (int idx = tid; idx < 12544; idx += blockDim.x) {
                    int y = 16 + (idx / 112), x = 16 + (idx % 112);
                    s1 += whp144[y * 144 + x];
                }
                float mean_w = block_reduce_sum(s1, s_red) * (1.0f / 12544.0f);

                float sq = 0.0f, dot_tw = 0.0f;
                for (int idx = tid; idx < 12544; idx += blockDim.x) {
                    int y = 16 + (idx / 112), x = 16 + (idx % 112);
                    float v = whp144[y * 144 + x] - mean_w;
                    sq += v * v;
                    dot_tw += v * Tu[idx];
                }
                float wn = sqrtf(block_reduce_sum(sq, s_red));
                float dot_tot = block_reduce_sum(dot_tw, s_red);
                if (wn < 1e-6f) break;
                float inv_wn = 1.0f / wn;
                float cc = dot_tot * inv_wn;

                if (tid == 0) {
                    if (cc > s_best_cc + 1e-4f) {
                        s_best_cc = cc;
                        for (int i = 0; i < 9; ++i) s_H_best[i] = s_H_cur[i];
                        s_no_imp = 0;
                    } else {
                        if (cc > s_best_cc) {
                            s_best_cc = cc;
                            for (int i = 0; i < 9; ++i) s_H_best[i] = s_H_cur[i];
                        }
                        s_no_imp++;
                    }
                    if (!v36_ecc) {
                        if (is_blur) {
                            if (it_k >= 2 && s_best_cc < 0.20f) s_break = 1;
                            if (s_no_imp >= 2 && cc < s_best_cc - 0.008f) s_break = 1;
                        } else {
                            if (it_k >= 3 && s_best_cc < 0.22f) s_break = 1;
                            if (s_no_imp >= 2 && s_best_cc >= 0.40f) s_break = 1;
                        }
                    }
                    if (it_k + 1 == n_it) s_break = 1;
                }
                __syncthreads();
                if (s_break) break;

                // dp = H_inv_JT @ (W_u * inv_denom - T_u)
                float inv_denom = 1.0f / fmaxf(0.30f, cc);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int idx = tid; idx < 12544; idx += blockDim.x) {
                    int y = 16 + (idx / 112), x = 16 + (idx % 112);
                    float err = (whp144[y * 144 + x] - mean_w) * inv_wn * inv_denom - Tu[idx];
                    d0 += HJ[idx] * err;
                    d1 += HJ[12544 + idx] * err;
                    d2 += HJ[25088 + idx] * err;
                    d3 += HJ[37632 + idx] * err;
                }
                float dp0 = block_reduce_sum(d0, s_red);
                float dp1 = block_reduce_sum(d1, s_red);
                float dp2 = block_reduce_sum(d2, s_red);
                float dp3 = block_reduce_sum(d3, s_red);

                if (tid == 0) {
                    if (!isfinite(dp0) || !isfinite(dp1) || !isfinite(dp2) || !isfinite(dp3)) {
                        s_break = 1;
                    } else {
                        double dx = fmax(-2.5, fmin(2.5, (double)dp0));
                        double dy = fmax(-2.5, fmin(2.5, (double)dp1));
                        double ds = fmax(-0.035, fmin(0.035, (double)dp2));
                        double dth = fmax(-0.035, fmin(0.035, (double)dp3));
                        double c_s = (1.0 + ds) * cos(dth);
                        double s_s = (1.0 + ds) * sin(dth);
                        double D[9] = {
                            c_s, -s_s, 63.5 - c_s * 63.5 + s_s * 63.5 + dx,
                            s_s,  c_s, 63.5 - s_s * 63.5 - c_s * 63.5 + dy,
                            0.0,  0.0, 1.0
                        };
                        double Hnxt[9];
                        mul3x3_d(D, s_H_cur, Hnxt);
                        for (int i = 0; i < 9; ++i) s_H_cur[i] = Hnxt[i];
                        if (fabs(dx) < tol_xy && fabs(dy) < tol_xy && fabs(ds) < tol_sr && fabs(dth) < tol_sr) {
                            s_break = 1;
                        }
                    }
                }
                __syncthreads();
                if (s_break) break;
            }
            if (tid < 9) s_H_cur[tid] = s_H_best[tid];
            __syncthreads();
        }

        // ---- 4) Validate M_rel = H_cur @ inv(H_init): det in [0.82, 1.22], max drift <= 8.0 px ----
        if (tid == 0) {
            double Hinit_inv[9], Mrel[9];
            bool valid_rel = inv3x3_d(s_H_init, Hinit_inv);
            if (valid_rel) {
                mul3x3_d(s_H_cur, Hinit_inv, Mrel);
                for (int i = 0; i < 9; ++i) if (!isfinite(Mrel[i])) valid_rel = false;
                double det2 = Mrel[0] * Mrel[4] - Mrel[1] * Mrel[3];
                if (!(det2 >= 0.82 && det2 <= 1.22)) valid_rel = false;
                if (valid_rel) {
                    double qx[4] = {0.0, 127.0, 127.0, 0.0};
                    double qy[4] = {0.0, 0.0, 127.0, 127.0};
                    double max_d = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        double w = Mrel[6]*qx[c] + Mrel[7]*qy[c] + Mrel[8];
                        double mx = (Mrel[0]*qx[c] + Mrel[1]*qy[c] + Mrel[2]) / w;
                        double my = (Mrel[3]*qx[c] + Mrel[4]*qy[c] + Mrel[5]) / w;
                        if (!isfinite(mx) || !isfinite(my)) valid_rel = false;
                        max_d = fmax(max_d, hypot(mx - qx[c], my - qy[c]));
                    }
                    if (max_d > 8.0) valid_rel = false;
                }
            }
            if (!valid_rel) {
                for (int i = 0; i < 9; ++i) s_H_cur[i] = s_H_init[i];
            }
        }
        __syncthreads();
    }

    if (tid < 9) k_H[k * 9 + tid] = s_H_cur[tid];

    // ---- 5) Final RGB 144x144x3 warp + valid_mask fraction on inner 128x128 ----
    if (tid == 0) {
        double H_pad[9];
        H_pad[0] = s_H_cur[0] + 8.0*s_H_cur[6]; H_pad[1] = s_H_cur[1] + 8.0*s_H_cur[7]; H_pad[2] = s_H_cur[2] + 8.0*s_H_cur[8];
        H_pad[3] = s_H_cur[3] + 8.0*s_H_cur[6]; H_pad[4] = s_H_cur[4] + 8.0*s_H_cur[7]; H_pad[5] = s_H_cur[5] + 8.0*s_H_cur[8];
        H_pad[6] = s_H_cur[6];                  H_pad[7] = s_H_cur[7];                  H_pad[8] = s_H_cur[8];
        s_ok = inv3x3_d(H_pad, s_Hroi_inv) ? 1 : 0;
        if (s_ok) {
            auto mp = [&](double u, double v, double& ox, double& oy) {
                double w = s_Hroi_inv[6]*u + s_Hroi_inv[7]*v + s_Hroi_inv[8];
                ox = (s_Hroi_inv[0]*u + s_Hroi_inv[1]*v + s_Hroi_inv[2]) / w;
                oy = (s_Hroi_inv[3]*u + s_Hroi_inv[4]*v + s_Hroi_inv[5]) / w;
            };
            double c0x, c0y, c1x, c1y, c3x, c3y;
            mp(0,0,c0x,c0y); mp(143,0,c1x,c1y); mp(0,143,c3x,c3y);
            s_sjac = (float)(0.5 * (hypot(c1x-c0x,c1y-c0y) + hypot(c3x-c0x,c3y-c0y)) / 144.0);
            if (!isfinite(s_sjac) || s_sjac <= 0.0f) s_ok = 0;
        }
    }
    __syncthreads();

    u8* dst_rgb = out_w144 + (size_t)k * (144 * 144 * 3);
    if (!s_ok) {
        for (int idx = tid; idx < 144 * 144 * 3; idx += blockDim.x) dst_rgb[idx] = 0;
        if (tid == 0) out_v128[k] = 0.0f;
        return;
    }

    float sjac_f = s_sjac;
    float sig_f = (sjac_f > 1.25f) ? (0.44f * sqrtf(fmaxf(0.0f, sjac_f * sjac_f - 1.0f))) : 0.0f;
    int rad_f = (sig_f >= 0.25f) ? min(7, max(1, (int)ceilf(sig_f * 2.8f))) : 0;
    float inv2s2_f = (sig_f >= 0.25f) ? (-0.5f / (sig_f * sig_f)) : 0.0f;

    int v_cnt = 0;
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int oy = idx / 144, ox = idx - oy * 144;
        double d = s_Hroi_inv[6]*ox + s_Hroi_inv[7]*oy + s_Hroi_inv[8];
        float fx = (float)((s_Hroi_inv[0]*ox + s_Hroi_inv[1]*oy + s_Hroi_inv[2]) / d);
        float fy = (float)((s_Hroi_inv[3]*ox + s_Hroi_inv[4]*oy + s_Hroi_inv[5]) / d);
        int ixn = (int)lrintf(fx), iyn = (int)lrintf(fy);
        if (ox >= 8 && ox < 136 && oy >= 8 && oy < 136 && ixn >= 0 && ixn < rw && iyn >= 0 && iyn < rh) {
            v_cnt++;
        }

        float r_v = 0.0f, g_v = 0.0f, b_v = 0.0f;
        if (rad_f > 0) {
            int icx = (int)floorf(fx + 0.5f), icy = (int)floorf(fy + 0.5f);
            float gwx[15], gwy[15];
            float swx = 0.0f, swy = 0.0f;
            for (int d_i = -rad_f; d_i <= rad_f; ++d_i) {
                float dx_f = (float)(icx + d_i) - fx;
                float dy_f = (float)(icy + d_i) - fy;
                float vx = expf(dx_f * dx_f * inv2s2_f);
                float vy = expf(dy_f * dy_f * inv2s2_f);
                gwx[d_i + rad_f] = vx; swx += vx;
                gwy[d_i + rad_f] = vy; swy += vy;
            }
            float iw = (swx * swy > 1e-6f) ? (1.0f / (swx * swy)) : 0.0f;
            for (int dy = -rad_f; dy <= rad_f; ++dy) {
                int sy = icy + dy;
                if (sy < 0 || sy >= rh) continue;
                const u8* rp = rgb + (size_t)sy * rw * 3;
                float rr = 0.0f, gg = 0.0f, bb = 0.0f;
                for (int dx = -rad_f; dx <= rad_f; ++dx) {
                    int sx = icx + dx;
                    if (sx >= 0 && sx < rw) {
                        const u8* px = rp + sx * 3;
                        float wx_v = gwx[dx + rad_f];
                        rr += wx_v * (float)px[0];
                        gg += wx_v * (float)px[1];
                        bb += wx_v * (float)px[2];
                    }
                }
                float wy_v = gwy[dy + rad_f];
                r_v += wy_v * rr; g_v += wy_v * gg; b_v += wy_v * bb;
            }
            r_v *= iw; g_v *= iw; b_v *= iw;
        } else {
            int ix = (int)floorf(fx), iy = (int)floorf(fy);
            float wx[4], wy[4];
            cubic_weights(fx - (float)ix, wx);
            cubic_weights(fy - (float)iy, wy);
            #pragma unroll
            for (int dy = -1; dy <= 2; ++dy) {
                int yy = iy + dy;
                if (yy >= 0 && yy < rh) {
                    const u8* rp = rgb + (size_t)yy * rw * 3;
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f;
                    #pragma unroll
                    for (int dx = -1; dx <= 2; ++dx) {
                        int xx = ix + dx;
                        if (xx >= 0 && xx < rw) {
                            const u8* px = rp + xx * 3;
                            float w = wx[dx + 1];
                            rr += w * (float)px[0];
                            gg += w * (float)px[1];
                            bb += w * (float)px[2];
                        }
                    }
                    float w = wy[dy + 1];
                    r_v += w * rr; g_v += w * gg; b_v += w * bb;
                }
            }
        }
        u8* op = dst_rgb + idx * 3;
        op[0] = (u8)min(255, max(0, __float2int_rn(r_v)));
        op[1] = (u8)min(255, max(0, __float2int_rn(g_v)));
        op[2] = (u8)min(255, max(0, __float2int_rn(b_v)));
    }
    float vfrac = block_reduce_sum((float)v_cnt, s_red) * (1.0f / 16384.0f);
    if (tid == 0) out_v128[k] = vfrac;
    if (vfrac < 0.35f) {
        if (tid == 0) out_alive[k] = 0;
        return;
    }

    // ---- 6) In-VRAM quick photometric screen (exact zncc_raw, hp0, q_sh/w_sh, blur2 flag) ----
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        const u8* op = dst_rgb + idx * 3;
        w144[idx] = rgb_to_gray_f(op[0], op[1], op[2]);
    }
    __syncthreads();
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int y = idx / 144, x = idx - y * 144;
        float acc = 0.0f;
        #pragma unroll
        for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * w144[y * 144 + reflect101(x + t, 144)];
        tmp144[idx] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int y = idx / 144, x = idx - y * 144;
        float acc = 0.0f;
        #pragma unroll
        for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * tmp144[reflect101(y + t, 144) * 144 + x];
        whp144[idx] = w144[idx] - acc;
    }
    __syncthreads();

    const float* qg_p2 = q_g + (size_t)qi * 16384;
    const float* qhp_p2 = q_hp + (size_t)qi * 16384;
    float sg_a = 0.0f, sg_b = 0.0f, sh_a = 0.0f, sh_b = 0.0f, m_cnt = 0.0f;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + (idx / 124), x = 2 + (idx % 124);
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* op = dst_rgb + i144 * 3;
        if (op[0] | op[1] | op[2]) {
            int i128 = y * 128 + x;
            sg_a += qg_p2[i128];  sg_b += w144[i144];
            sh_a += qhp_p2[i128]; sh_b += whp144[i144];
            m_cnt += 1.0f;
        }
    }
    float tot_m = block_reduce_sum(m_cnt, s_red);
    if (tot_m < 32.0f) {
        if (tid == 0) out_alive[k] = 0;
        return;
    }
    float inv_m = 1.0f / tot_m;
    float mg_a = block_reduce_sum(sg_a, s_red) * inv_m;
    float mg_b = block_reduce_sum(sg_b, s_red) * inv_m;
    float mh_a = block_reduce_sum(sh_a, s_red) * inv_m;
    float mh_b = block_reduce_sum(sh_b, s_red) * inv_m;

    float ga2 = 0.0f, gb2 = 0.0f, gab = 0.0f, ha2 = 0.0f, hb2 = 0.0f, hab = 0.0f;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + (idx / 124), x = 2 + (idx % 124);
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* op = dst_rgb + i144 * 3;
        if (op[0] | op[1] | op[2]) {
            int i128 = y * 128 + x;
            float da = qg_p2[i128] - mg_a, db = w144[i144] - mg_b;
            ga2 += da * da; gb2 += db * db; gab += da * db;
            float ea = qhp_p2[i128] - mh_a, eb = whp144[i144] - mh_b;
            ha2 += ea * ea; hb2 += eb * eb; hab += ea * eb;
        }
    }
    float t_ga2 = block_reduce_sum(ga2, s_red);
    float t_gb2 = block_reduce_sum(gb2, s_red);
    float t_gab = block_reduce_sum(gab, s_red);
    float t_ha2 = block_reduce_sum(ha2, s_red);
    float t_hb2 = block_reduce_sum(hb2, s_red);
    float t_hab = block_reduce_sum(hab, s_red);

    if (tid == 0) {
        float dg = sqrtf(t_ga2 * t_gb2);
        float zncc_raw = (dg > 1e-6f) ? (t_gab / dg) : 0.0f;
        float dh = sqrtf(t_ha2 * t_hb2);
        float hp0 = (dh > 1e-6f) ? (t_hab / dh) : 0.0f;
        float q_sh = sqrtf(t_ha2 * inv_m) / fmaxf(2.0f, sqrtf(t_ga2 * inv_m));
        float w_sh = sqrtf(t_hb2 * inv_m) / fmaxf(2.0f, sqrtf(t_gb2 * inv_m));
        float sharp_ratio = q_sh / fmaxf(1e-4f, w_sh);
        out_hp0[k] = hp0;
        out_zncc[k] = zncc_raw;
        // Exact blur2 trigger check (conservative: 0.80 instead of 0.78 on [2:-2] vs [4:-4])
        bool need_b2 = (vfrac >= 0.50f && hp0 < 0.90f && (q_sh < 0.80f * w_sh));
        out_need_blur2[k] = need_b2 ? 1 : 0;
        // Exact fast-reject when sharp_ratio >= 0.92 (no PSF blur loop runs in _score_warped_patch)
        // or when hp0 is clearly too low even with PSF blur!
        if (!need_b2 && zncc_raw < 0.45f && ((sharp_ratio >= 0.92f && hp0 < 0.25f) || (hp0 < 0.14f))) {
            out_alive[k] = 0;
        }
    }
}

// ---------- Kernel 7: GPU Blurry 2nd-ECC pass (_refine_sim2_ecc with ecc_blur_sig=1.2/1.5, coarse=False) ----------
extern "C" __global__ void k_ecc_blur2_batch(
    const u8* __restrict__ rgbs,
    const i64* __restrict__ roi_off,
    const i32* __restrict__ roi_rw,
    const i32* __restrict__ roi_rh,
    const i32* __restrict__ b_roi_id,
    const i32* __restrict__ b_qi,
    const float* __restrict__ b_blur_sig,  // [B] 1.2f or 1.5f
    const float* __restrict__ q_g,         // [Q, 128*128]
    const float* __restrict__ q_hp,        // [Q, 128*128]
    const float* __restrict__ q_Tu0,       // [Q, 12544]
    const float* __restrict__ q_HJ0,       // [Q, 4*12544]
    const i32* __restrict__ q_ok0,         // [Q]
    int ecc_mode,
    double* __restrict__ b_H,              // [B, 9] in: seed H, out: refined H
    float* __restrict__ ws_buf,            // [B, WS_STRIDE]
    u8* __restrict__ out_w144,             // [B, 144*144*3]
    float* __restrict__ out_v128,          // [B]
    i32* __restrict__ out_ok,              // [B] 1=valid refinement
    float* __restrict__ out_hp2,           // [B]
    float* __restrict__ out_zncc2          // [B]
) {
    int k = blockIdx.x;
    int tid = threadIdx.x;
    int r = b_roi_id[k];
    int rw = roi_rw[r];
    int rh = roi_rh[r];
    int qi = b_qi[k];
    if (q_ok0[qi] == 0) { if (tid == 0) out_ok[k] = 0; return; }
    const u8* rgb = rgbs + roi_off[r];
    float bsig = b_blur_sig[k];

    float* ws = ws_buf + (size_t)k * WS_STRIDE;
    float* roi_g = ws;
    float* w144 = ws + 65536;
    float* tmp144 = w144 + 20736;
    float* whp144 = tmp144 + 20736;

    __shared__ double s_H_init[9];
    __shared__ double s_H_cur[9];
    __shared__ double s_H_best[9];
    __shared__ double s_Tshift[9];
    __shared__ double s_Hroi_inv[9];
    __shared__ float s_red[32];
    __shared__ float s_bg[17];
    __shared__ int s_brad;
    __shared__ int s_x0, s_y0, s_x1, s_y1, s_nw, s_nh, s_ok, s_break, s_no_imp;
    __shared__ float s_sjac, s_best_cc;

    if (tid < 9) {
        s_H_init[tid] = b_H[k * 9 + tid];
        s_H_cur[tid] = s_H_init[tid];
        s_H_best[tid] = s_H_init[tid];
    }
    if (tid == 0) {
        out_ok[k] = 0;
        out_v128[k] = 0.0f;
        out_hp2[k] = 0.0f;
        out_zncc2[k] = 0.0f;
        int rad = min(8, max(2, (int)lrintf(bsig * 4.0f)));
        s_brad = rad;
        float gsum = 0.0f;
        for (int t = -rad; t <= rad; ++t) {
            float v = expf(-0.5f * (float)(t * t) / (bsig * bsig));
            s_bg[t + rad] = v;
            gsum += v;
        }
        for (int t = 0; t <= 2 * rad; ++t) s_bg[t] /= gsum;

        double H_pad[9], H_inv0[9];
        H_pad[0] = s_H_cur[0] + 8.0*s_H_cur[6]; H_pad[1] = s_H_cur[1] + 8.0*s_H_cur[7]; H_pad[2] = s_H_cur[2] + 8.0*s_H_cur[8];
        H_pad[3] = s_H_cur[3] + 8.0*s_H_cur[6]; H_pad[4] = s_H_cur[4] + 8.0*s_H_cur[7]; H_pad[5] = s_H_cur[5] + 8.0*s_H_cur[8];
        H_pad[6] = s_H_cur[6];                  H_pad[7] = s_H_cur[7];                  H_pad[8] = s_H_cur[8];
        s_ok = inv3x3_d(H_pad, H_inv0) ? 1 : 0;
        if (s_ok) {
            double gx[4], gy[4];
            double us[4] = {0.0, 143.0, 143.0, 0.0};
            double vs[4] = {0.0, 0.0, 143.0, 143.0};
            double mnx = 1e30, mny = 1e30, mxx = -1e30, mxy = -1e30;
            for (int c = 0; c < 4; ++c) {
                double w = H_inv0[6]*us[c] + H_inv0[7]*vs[c] + H_inv0[8];
                gx[c] = (H_inv0[0]*us[c] + H_inv0[1]*vs[c] + H_inv0[2]) / w;
                gy[c] = (H_inv0[3]*us[c] + H_inv0[4]*vs[c] + H_inv0[5]) / w;
                if (!isfinite(gx[c]) || !isfinite(gy[c])) s_ok = 0;
                mnx = fmin(mnx, gx[c]); mny = fmin(mny, gy[c]);
                mxx = fmax(mxx, gx[c]); mxy = fmax(mxy, gy[c]);
            }
            s_sjac = (float)(0.5 * (hypot(gx[1]-gx[0], gy[1]-gy[0]) + hypot(gx[3]-gx[0], gy[3]-gy[0])) / 144.0);
            if (!(s_sjac >= 0.2f && s_sjac <= 12.0f)) s_ok = 0;
            int pad = max(20, (int)lrintf(14.0f * fmaxf(1.0f, s_sjac)));
            s_x0 = max(0, (int)floor(mnx) - pad);
            s_y0 = max(0, (int)floor(mny) - pad);
            s_x1 = min(rw, (int)ceil(mxx) + pad);
            s_y1 = min(rh, (int)ceil(mxy) + pad);
            if (s_x1 <= s_x0 + 8 || s_y1 <= s_y0 + 8) s_ok = 0;
            if (s_ok) {
                int bw = s_x1 - s_x0, bh = s_y1 - s_y0;
                bool v36_ecc = (ecc_mode == 1);
                float ds_p = (s_sjac > (v36_ecc ? 6.5f : 1.80f)) ? (((v36_ecc || s_sjac > 6.5f) ? 1.05f : 1.25f) / s_sjac) : 1.0f;
                int nw = max(16, (int)lrintf((float)bw * ds_p));
                int nh = max(16, (int)lrintf((float)bh * ds_p));
                if (nw > MAX_ROIG || nh > MAX_ROIG) {
                    float cap = (float)MAX_ROIG / (float)max(nw, nh);
                    nw = max(16, (int)floorf((float)nw * cap));
                    nh = max(16, (int)floorf((float)nh * cap));
                }
                s_nw = nw; s_nh = nh;
                double sx = (double)bw / (double)nw, sy = (double)bh / (double)nh;
                s_Tshift[0] = sx;  s_Tshift[1] = 0.0; s_Tshift[2] = (double)s_x0 + 0.5*sx - 0.5;
                s_Tshift[3] = 0.0; s_Tshift[4] = sy;  s_Tshift[5] = (double)s_y0 + 0.5*sy - 0.5;
                s_Tshift[6] = 0.0; s_Tshift[7] = 0.0; s_Tshift[8] = 1.0;
            }
        }
    }
    __syncthreads();
    if (!s_ok) return;

    int x0 = s_x0, y0 = s_y0, bw = s_x1 - s_x0, bh = s_y1 - s_y0;
    int nw = s_nw, nh = s_nh;
    float scx = (float)bw / (float)nw, scy = (float)bh / (float)nh;
    bool need_area = (nw < bw || nh < bh);
    for (int idx = tid; idx < nw * nh; idx += blockDim.x) {
        int oy = idx / nw, ox = idx - oy * nw;
        if (need_area) {
            float fx0 = (float)ox * scx, fx1 = (float)(ox + 1) * scx;
            float fy0 = (float)oy * scy, fy1 = (float)(oy + 1) * scy;
            int sx0 = (int)floorf(fx0), sx1 = min(bw, (int)ceilf(fx1));
            int sy0 = (int)floorf(fy0), sy1 = min(bh, (int)ceilf(fy1));
            float acc = 0.0f, wsum = 0.0f;
            for (int sy = sy0; sy < sy1; ++sy) {
                float wy = fminf(fy1, (float)(sy + 1)) - fmaxf(fy0, (float)sy);
                const u8* rp = rgb + (size_t)(y0 + sy) * rw * 3;
                for (int sx = sx0; sx < sx1; ++sx) {
                    float wx = fminf(fx1, (float)(sx + 1)) - fmaxf(fx0, (float)sx);
                    float w = wx * wy;
                    const u8* px = rp + (x0 + sx) * 3;
                    acc += w * rgb_to_gray_f(px[0], px[1], px[2]);
                    wsum += w;
                }
            }
            roi_g[idx] = (wsum > 1e-6f) ? (acc / wsum) : 0.0f;
        } else {
            const u8* px = rgb + ((size_t)(y0 + oy) * rw + (x0 + ox)) * 3;
            roi_g[idx] = rgb_to_gray_f(px[0], px[1], px[2]);
        }
    }
    __syncthreads();

    bool v36_ecc = (ecc_mode == 1);
    float tol_xy = v36_ecc ? 1e-3f : ((ecc_mode == 2) ? 0.01f : 0.02f);
    float tol_sr = v36_ecc ? 1e-4f : ((ecc_mode == 2) ? 3e-4f : 5e-4f);
    const float* Tu = q_Tu0 + (size_t)qi * 12544;
    const float* HJ = q_HJ0 + (size_t)qi * 50176;
    int brad = s_brad;

    if (tid == 0) { s_best_cc = -9.0f; s_no_imp = 0; s_break = 0; }
    __syncthreads();

    for (int it_k = 0; it_k < 14; ++it_k) {
        if (tid == 0) {
            double Hp[9], Hroi[9];
            Hp[0] = s_H_cur[0] + 8.0*s_H_cur[6]; Hp[1] = s_H_cur[1] + 8.0*s_H_cur[7]; Hp[2] = s_H_cur[2] + 8.0*s_H_cur[8];
            Hp[3] = s_H_cur[3] + 8.0*s_H_cur[6]; Hp[4] = s_H_cur[4] + 8.0*s_H_cur[7]; Hp[5] = s_H_cur[5] + 8.0*s_H_cur[8];
            Hp[6] = s_H_cur[6];                  Hp[7] = s_H_cur[7];                  Hp[8] = s_H_cur[8];
            mul3x3_d(Hp, s_Tshift, Hroi);
            if (!inv3x3_d(Hroi, s_Hroi_inv)) s_break = 1;
        }
        __syncthreads();
        if (s_break) break;

        for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
            int oy = idx / 144, ox = idx - oy * 144;
            double d = s_Hroi_inv[6]*ox + s_Hroi_inv[7]*oy + s_Hroi_inv[8];
            float fx = (float)((s_Hroi_inv[0]*ox + s_Hroi_inv[1]*oy + s_Hroi_inv[2]) / d);
            float fy = (float)((s_Hroi_inv[3]*ox + s_Hroi_inv[4]*oy + s_Hroi_inv[5]) / d);
            w144[idx] = sample_cubic_f(roi_g, nw, nh, fx, fy);
        }
        __syncthreads();
        // Blur w144 by ecc_blur_sig BEFORE HP!
        for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
            int y = idx / 144, x = idx - y * 144;
            float acc = 0.0f;
            for (int t = -brad; t <= brad; ++t) acc += s_bg[t + brad] * w144[y * 144 + reflect101(x + t, 144)];
            tmp144[idx] = acc;
        }
        __syncthreads();
        for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
            int y = idx / 144, x = idx - y * 144;
            float acc = 0.0f;
            for (int t = -brad; t <= brad; ++t) acc += s_bg[t + brad] * tmp144[reflect101(y + t, 144) * 144 + x];
            w144[idx] = acc;
        }
        __syncthreads();
        // 15x15 sigma=3.0 HP -> whp144
        for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
            int y = idx / 144, x = idx - y * 144;
            float acc = 0.0f;
            #pragma unroll
            for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * w144[y * 144 + reflect101(x + t, 144)];
            tmp144[idx] = acc;
        }
        __syncthreads();
        for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
            int y = idx / 144, x = idx - y * 144;
            float acc = 0.0f;
            #pragma unroll
            for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * tmp144[reflect101(y + t, 144) * 144 + x];
            whp144[idx] = w144[idx] - acc;
        }
        __syncthreads();

        float s1 = 0.0f;
        for (int idx = tid; idx < 12544; idx += blockDim.x) {
            int y = 16 + (idx / 112), x = 16 + (idx % 112);
            s1 += whp144[y * 144 + x];
        }
        float mean_w = block_reduce_sum(s1, s_red) * (1.0f / 12544.0f);
        float sq = 0.0f, dot_tw = 0.0f;
        for (int idx = tid; idx < 12544; idx += blockDim.x) {
            int y = 16 + (idx / 112), x = 16 + (idx % 112);
            float v = whp144[y * 144 + x] - mean_w;
            sq += v * v;
            dot_tw += v * Tu[idx];
        }
        float wn = sqrtf(block_reduce_sum(sq, s_red));
        float dot_tot = block_reduce_sum(dot_tw, s_red);
        if (wn < 1e-6f) break;
        float inv_wn = 1.0f / wn;
        float cc = dot_tot * inv_wn;

        if (tid == 0) {
            if (cc > s_best_cc + 1e-4f) {
                s_best_cc = cc;
                for (int i = 0; i < 9; ++i) s_H_best[i] = s_H_cur[i];
                s_no_imp = 0;
            } else {
                if (cc > s_best_cc) {
                    s_best_cc = cc;
                    for (int i = 0; i < 9; ++i) s_H_best[i] = s_H_cur[i];
                }
                s_no_imp++;
            }
            if (!v36_ecc) {
                if (it_k >= 3 && s_best_cc < 0.22f) s_break = 1;
                if (s_no_imp >= 2 && s_best_cc >= 0.40f) s_break = 1;
            }
            if (it_k + 1 == 14) s_break = 1;
        }
        __syncthreads();
        if (s_break) break;

        float inv_denom = 1.0f / fmaxf(0.30f, cc);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int idx = tid; idx < 12544; idx += blockDim.x) {
            int y = 16 + (idx / 112), x = 16 + (idx % 112);
            float err = (whp144[y * 144 + x] - mean_w) * inv_wn * inv_denom - Tu[idx];
            d0 += HJ[idx] * err;
            d1 += HJ[12544 + idx] * err;
            d2 += HJ[25088 + idx] * err;
            d3 += HJ[37632 + idx] * err;
        }
        float dp0 = block_reduce_sum(d0, s_red);
        float dp1 = block_reduce_sum(d1, s_red);
        float dp2 = block_reduce_sum(d2, s_red);
        float dp3 = block_reduce_sum(d3, s_red);
        if (tid == 0) {
            if (!isfinite(dp0) || !isfinite(dp1) || !isfinite(dp2) || !isfinite(dp3)) {
                s_break = 1;
            } else {
                double dx = fmax(-2.5, fmin(2.5, (double)dp0));
                double dy = fmax(-2.5, fmin(2.5, (double)dp1));
                double ds = fmax(-0.035, fmin(0.035, (double)dp2));
                double dth = fmax(-0.035, fmin(0.035, (double)dp3));
                double c_s = (1.0 + ds) * cos(dth);
                double s_s = (1.0 + ds) * sin(dth);
                double D[9] = {
                    c_s, -s_s, 63.5 - c_s * 63.5 + s_s * 63.5 + dx,
                    s_s,  c_s, 63.5 - s_s * 63.5 - c_s * 63.5 + dy,
                    0.0,  0.0, 1.0
                };
                double Hnxt[9];
                mul3x3_d(D, s_H_cur, Hnxt);
                for (int i = 0; i < 9; ++i) s_H_cur[i] = Hnxt[i];
                if (fabs(dx) < tol_xy && fabs(dy) < tol_xy && fabs(ds) < tol_sr && fabs(dth) < tol_sr) s_break = 1;
            }
        }
        __syncthreads();
        if (s_break) break;
    }

    // Validate M_rel = H_best @ inv(H_init)
    if (tid == 0) {
        double Hinit_inv[9], Mrel[9];
        bool valid_rel = inv3x3_d(s_H_init, Hinit_inv);
        if (valid_rel) {
            mul3x3_d(s_H_best, Hinit_inv, Mrel);
            for (int i = 0; i < 9; ++i) if (!isfinite(Mrel[i])) valid_rel = false;
            double det2 = Mrel[0]*Mrel[4] - Mrel[1]*Mrel[3];
            if (!(det2 >= 0.82 && det2 <= 1.22)) valid_rel = false;
            if (valid_rel) {
                double qx[4] = {0.0, 127.0, 127.0, 0.0};
                double qy[4] = {0.0, 0.0, 127.0, 127.0};
                double max_d = 0.0;
                for (int c = 0; c < 4; ++c) {
                    double w = Mrel[6]*qx[c] + Mrel[7]*qy[c] + Mrel[8];
                    double mx = (Mrel[0]*qx[c] + Mrel[1]*qy[c] + Mrel[2]) / w;
                    double my = (Mrel[3]*qx[c] + Mrel[4]*qy[c] + Mrel[5]) / w;
                    if (!isfinite(mx) || !isfinite(my)) valid_rel = false;
                    max_d = fmax(max_d, hypot(mx - qx[c], my - qy[c]));
                }
                if (max_d > 8.0) valid_rel = false;
            }
        }
        s_ok = valid_rel ? 1 : 0;
        if (s_ok) {
            double H_pad[9];
            H_pad[0] = s_H_best[0] + 8.0*s_H_best[6]; H_pad[1] = s_H_best[1] + 8.0*s_H_best[7]; H_pad[2] = s_H_best[2] + 8.0*s_H_best[8];
            H_pad[3] = s_H_best[3] + 8.0*s_H_best[6]; H_pad[4] = s_H_best[4] + 8.0*s_H_best[7]; H_pad[5] = s_H_best[5] + 8.0*s_H_best[8];
            H_pad[6] = s_H_best[6];                   H_pad[7] = s_H_best[7];                   H_pad[8] = s_H_best[8];
            if (!inv3x3_d(H_pad, s_Hroi_inv)) s_ok = 0;
            else {
                auto mp = [&](double u, double v, double& ox, double& oy) {
                    double w = s_Hroi_inv[6]*u + s_Hroi_inv[7]*v + s_Hroi_inv[8];
                    ox = (s_Hroi_inv[0]*u + s_Hroi_inv[1]*v + s_Hroi_inv[2]) / w;
                    oy = (s_Hroi_inv[3]*u + s_Hroi_inv[4]*v + s_Hroi_inv[5]) / w;
                };
                double c0x, c0y, c1x, c1y, c3x, c3y;
                mp(0,0,c0x,c0y); mp(143,0,c1x,c1y); mp(0,143,c3x,c3y);
                s_sjac = (float)(0.5 * (hypot(c1x-c0x,c1y-c0y) + hypot(c3x-c0x,c3y-c0y)) / 144.0);
                if (!isfinite(s_sjac) || s_sjac <= 0.0f) s_ok = 0;
            }
        }
        out_ok[k] = s_ok;
    }
    __syncthreads();
    if (!s_ok) return;
    if (tid < 9) b_H[k * 9 + tid] = s_H_best[tid];

    u8* dst_rgb = out_w144 + (size_t)k * (144 * 144 * 3);
    float sjac_f = s_sjac;
    float sig_f = (sjac_f > 1.25f) ? (0.44f * sqrtf(fmaxf(0.0f, sjac_f * sjac_f - 1.0f))) : 0.0f;
    int rad_f = (sig_f >= 0.25f) ? min(7, max(1, (int)ceilf(sig_f * 2.8f))) : 0;
    float inv2s2_f = (sig_f >= 0.25f) ? (-0.5f / (sig_f * sig_f)) : 0.0f;
    int v_cnt = 0;
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int oy = idx / 144, ox = idx - oy * 144;
        double d = s_Hroi_inv[6]*ox + s_Hroi_inv[7]*oy + s_Hroi_inv[8];
        float fx = (float)((s_Hroi_inv[0]*ox + s_Hroi_inv[1]*oy + s_Hroi_inv[2]) / d);
        float fy = (float)((s_Hroi_inv[3]*ox + s_Hroi_inv[4]*oy + s_Hroi_inv[5]) / d);
        int ixn = (int)lrintf(fx), iyn = (int)lrintf(fy);
        if (ox >= 8 && ox < 136 && oy >= 8 && oy < 136 && ixn >= 0 && ixn < rw && iyn >= 0 && iyn < rh) v_cnt++;
        float r_v = 0.0f, g_v = 0.0f, b_v = 0.0f;
        if (rad_f > 0) {
            int icx = (int)floorf(fx + 0.5f), icy = (int)floorf(fy + 0.5f);
            float gwx[15], gwy[15];
            float swx = 0.0f, swy = 0.0f;
            for (int d_i = -rad_f; d_i <= rad_f; ++d_i) {
                float dx_f = (float)(icx + d_i) - fx;
                float dy_f = (float)(icy + d_i) - fy;
                float vx = expf(dx_f * dx_f * inv2s2_f);
                float vy = expf(dy_f * dy_f * inv2s2_f);
                gwx[d_i + rad_f] = vx; swx += vx;
                gwy[d_i + rad_f] = vy; swy += vy;
            }
            float iw = (swx * swy > 1e-6f) ? (1.0f / (swx * swy)) : 0.0f;
            for (int dy = -rad_f; dy <= rad_f; ++dy) {
                int sy = icy + dy;
                if (sy < 0 || sy >= rh) continue;
                const u8* rp = rgb + (size_t)sy * rw * 3;
                float rr = 0.0f, gg = 0.0f, bb = 0.0f;
                for (int dx = -rad_f; dx <= rad_f; ++dx) {
                    int sx = icx + dx;
                    if (sx >= 0 && sx < rw) {
                        const u8* px = rp + sx * 3;
                        float wx_v = gwx[dx + rad_f];
                        rr += wx_v * (float)px[0]; gg += wx_v * (float)px[1]; bb += wx_v * (float)px[2];
                    }
                }
                float wy_v = gwy[dy + rad_f];
                r_v += wy_v * rr; g_v += wy_v * gg; b_v += wy_v * bb;
            }
            r_v *= iw; g_v *= iw; b_v *= iw;
        } else {
            int ix = (int)floorf(fx), iy = (int)floorf(fy);
            float wx[4], wy[4];
            cubic_weights(fx - (float)ix, wx);
            cubic_weights(fy - (float)iy, wy);
            #pragma unroll
            for (int dy = -1; dy <= 2; ++dy) {
                int yy = iy + dy;
                if (yy >= 0 && yy < rh) {
                    const u8* rp = rgb + (size_t)yy * rw * 3;
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f;
                    #pragma unroll
                    for (int dx = -1; dx <= 2; ++dx) {
                        int xx = ix + dx;
                        if (xx >= 0 && xx < rw) {
                            const u8* px = rp + xx * 3;
                            float w = wx[dx + 1];
                            rr += w * (float)px[0]; gg += w * (float)px[1]; bb += w * (float)px[2];
                        }
                    }
                    float w = wy[dy + 1];
                    r_v += w * rr; g_v += w * gg; b_v += w * bb;
                }
            }
        }
        u8* op = dst_rgb + idx * 3;
        op[0] = (u8)min(255, max(0, __float2int_rn(r_v)));
        op[1] = (u8)min(255, max(0, __float2int_rn(g_v)));
        op[2] = (u8)min(255, max(0, __float2int_rn(b_v)));
    }
    float vfrac = block_reduce_sum((float)v_cnt, s_red) * (1.0f / 16384.0f);
    if (tid == 0) out_v128[k] = vfrac;
    if (vfrac < 0.35f) {
        if (tid == 0) out_ok[k] = 0;
        return;
    }

    // In-VRAM hp2 & zncc2 screen so garbage blur2 refinements never touch CPU _score_warped_patch
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        const u8* op = dst_rgb + idx * 3;
        w144[idx] = rgb_to_gray_f(op[0], op[1], op[2]);
    }
    __syncthreads();
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int y = idx / 144, x = idx - y * 144;
        float acc = 0.0f;
        #pragma unroll
        for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * w144[y * 144 + reflect101(x + t, 144)];
        tmp144[idx] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int y = idx / 144, x = idx - y * 144;
        float acc = 0.0f;
        #pragma unroll
        for (int t = -7; t <= 7; ++t) acc += c_g15_30[t + 7] * tmp144[reflect101(y + t, 144) * 144 + x];
        whp144[idx] = w144[idx] - acc;
    }
    __syncthreads();

    const float* qg_p2 = q_g + (size_t)qi * 16384;
    const float* qhp_p2 = q_hp + (size_t)qi * 16384;
    float sg_a = 0.0f, sg_b = 0.0f, sh_a = 0.0f, sh_b = 0.0f, m_cnt = 0.0f;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + (idx / 124), x = 2 + (idx % 124);
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* op = dst_rgb + i144 * 3;
        if (op[0] | op[1] | op[2]) {
            int i128 = y * 128 + x;
            sg_a += qg_p2[i128];  sg_b += w144[i144];
            sh_a += qhp_p2[i128]; sh_b += whp144[i144];
            m_cnt += 1.0f;
        }
    }
    float tot_m = block_reduce_sum(m_cnt, s_red);
    if (tot_m < 32.0f) {
        if (tid == 0) out_ok[k] = 0;
        return;
    }
    float inv_m = 1.0f / tot_m;
    float mg_a = block_reduce_sum(sg_a, s_red) * inv_m;
    float mg_b = block_reduce_sum(sg_b, s_red) * inv_m;
    float mh_a = block_reduce_sum(sh_a, s_red) * inv_m;
    float mh_b = block_reduce_sum(sh_b, s_red) * inv_m;
    float ga2 = 0.0f, gb2 = 0.0f, gab = 0.0f, ha2 = 0.0f, hb2 = 0.0f, hab = 0.0f;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + (idx / 124), x = 2 + (idx % 124);
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* op = dst_rgb + i144 * 3;
        if (op[0] | op[1] | op[2]) {
            int i128 = y * 128 + x;
            float da = qg_p2[i128] - mg_a, db = w144[i144] - mg_b;
            ga2 += da * da; gb2 += db * db; gab += da * db;
            float ea = qhp_p2[i128] - mh_a, eb = whp144[i144] - mh_b;
            ha2 += ea * ea; hb2 += eb * eb; hab += ea * eb;
        }
    }
    float t_ga2 = block_reduce_sum(ga2, s_red);
    float t_gb2 = block_reduce_sum(gb2, s_red);
    float t_gab = block_reduce_sum(gab, s_red);
    float t_ha2 = block_reduce_sum(ha2, s_red);
    float t_hb2 = block_reduce_sum(hb2, s_red);
    float t_hab = block_reduce_sum(hab, s_red);
    if (tid == 0) {
        float dg = sqrtf(t_ga2 * t_gb2);
        float dh = sqrtf(t_ha2 * t_hb2);
        out_zncc2[k] = (dg > 1e-6f) ? (t_gab / dg) : 0.0f;
        out_hp2[k] = (dh > 1e-6f) ? (t_hab / dh) : 0.0f;
    }
}

// ---------- Kernel 8: Exact GPU _score_warped_patch (need_grad=False) on 144x144x3 uint8 ----------
__device__ __forceinline__ double block_reduce_sum_d(double v, double* s_d) {
    int tid = threadIdx.x;
    s_d[tid] = v;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) s_d[tid] += s_d[tid + step];
        __syncthreads();
    }
    double res = s_d[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void gauss_sep_144(
    const float* src, float* tmp, float* dst, const float* kern, int rad
) {
    int tid = threadIdx.x;
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int y = idx / 144;
        int x = idx - y * 144;
        const float* row = src + y * 144;
        float acc = 0.0f;
        for (int d = -rad; d <= rad; ++d) {
            acc += kern[d + rad] * row[reflect101(x + d, 144)];
        }
        tmp[idx] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 144 * 144; idx += blockDim.x) {
        int y = idx / 144;
        int x = idx - y * 144;
        float acc = 0.0f;
        for (int d = -rad; d <= rad; ++d) {
            acc += kern[d + rad] * tmp[reflect101(y + d, 144) * 144 + x];
        }
        dst[idx] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ void gauss_psf_144(
    const float* src, float* tmp, float* dst, int sig_idx
) {
    if (sig_idx == 1) gauss_sep_144(src, tmp, dst, c_g5_045, 2);
    else if (sig_idx == 2) gauss_sep_144(src, tmp, dst, c_g7_070, 3);
    else if (sig_idx == 3) gauss_sep_144(src, tmp, dst, c_g11_120, 5);
    else if (sig_idx == 4) gauss_sep_144(src, tmp, dst, c_g15_180, 7);
    else gauss_sep_144(src, tmp, dst, c_g21_25, 10);
}

__device__ __forceinline__ float srgb_to_lin_f(u8 v) {
    float f = (float)v * (1.0f / 255.0f);
    return (f <= 0.04045f) ? (f * (1.0f / 12.92f)) : powf((f + 0.055f) * (1.0f / 1.055f), 2.4f);
}

__device__ __forceinline__ float lab_f_func(float t) {
    return (t > 0.008856f) ? cbrtf(t) : (7.787f * t + (16.0f / 116.0f));
}

__device__ __forceinline__ void rgb_to_lab_cv_u8(u8 R, u8 G, u8 B, float& oL, float& oa, float& ob) {
    float r = srgb_to_lin_f(R);
    float g = srgb_to_lin_f(G);
    float b = srgb_to_lin_f(B);
    float X = (0.412453f * r + 0.357580f * g + 0.180423f * b) * (1.0f / 0.950456f);
    float Y = (0.212671f * r + 0.715160f * g + 0.072169f * b);
    float Z = (0.019334f * r + 0.119193f * g + 0.950227f * b) * (1.0f / 1.088754f);
    float fx = lab_f_func(X);
    float fy = lab_f_func(Y);
    float fz = lab_f_func(Z);
    float L = (Y > 0.008856f) ? (116.0f * fy - 16.0f) : (903.3f * Y);
    float a = 500.0f * (fx - fy) + 128.0f;
    float bb = 200.0f * (fy - fz) + 128.0f;
    float Lu = rintf(L * 2.55f);
    float au = rintf(a);
    float bu = rintf(bb);
    oL = fminf(255.0f, fmaxf(0.0f, Lu));
    oa = fminf(255.0f, fmaxf(0.0f, au));
    ob = fminf(255.0f, fmaxf(0.0f, bu));
}

__device__ __forceinline__ float zncc_box_144(
    const float* q128,
    const float* w144,
    const u8* w144_rgb,
    int y0, int y1, int x0, int x1,
    int min_cnt,
    double* s_d,
    float* out_q_std,
    float* out_w_std
) {
    int tid = threadIdx.x;
    int bw = x1 - x0;
    int bh = y1 - y0;
    int ntot = bw * bh;
    double l_cnt = 0.0, l_sq = 0.0, l_sw = 0.0;
    for (int idx = tid; idx < ntot; idx += blockDim.x) {
        int y = y0 + idx / bw;
        int x = x0 + idx % bw;
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* p = w144_rgb + i144 * 3;
        if (p[0] | p[1] | p[2]) {
            l_cnt += 1.0;
            l_sq += (double)q128[y * 128 + x];
            l_sw += (double)w144[i144];
        }
    }
    double tot_c = block_reduce_sum_d(l_cnt, s_d);
    if (tot_c < (double)min_cnt) {
        if (out_q_std) *out_q_std = 0.0f;
        if (out_w_std) *out_w_std = 0.0f;
        return 0.0f;
    }
    double inv_c = 1.0 / tot_c;
    double mq = block_reduce_sum_d(l_sq, s_d) * inv_c;
    double mw = block_reduce_sum_d(l_sw, s_d) * inv_c;

    double l_qq = 0.0, l_ww = 0.0, l_qw = 0.0;
    for (int idx = tid; idx < ntot; idx += blockDim.x) {
        int y = y0 + idx / bw;
        int x = x0 + idx % bw;
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* p = w144_rgb + i144 * 3;
        if (p[0] | p[1] | p[2]) {
            double dq = (double)q128[y * 128 + x] - mq;
            double dw = (double)w144[i144] - mw;
            l_qq += dq * dq;
            l_ww += dw * dw;
            l_qw += dq * dw;
        }
    }
    double qq = block_reduce_sum_d(l_qq, s_d);
    double ww = block_reduce_sum_d(l_ww, s_d);
    double qw = block_reduce_sum_d(l_qw, s_d);
    if (out_q_std) *out_q_std = (float)sqrt(fmax(0.0, qq * inv_c));
    if (out_w_std) *out_w_std = (float)sqrt(fmax(0.0, ww * inv_c));
    double den = sqrt(qq * ww);
    return (den > 1e-6) ? (float)(qw / den) : 0.0f;
}

extern "C" __global__ void k_score_warped_patch_batch(
    const u8* __restrict__ w144_rgb_all,     // [K, 144*144*3]
    const float* __restrict__ v128_all,      // [K]
    const i32* __restrict__ k_qi,            // [K]
    const i32* __restrict__ active_mask,     // [K] (0 = skip)
    const float* __restrict__ qg_all,        // [Q, 128*128]
    const float* __restrict__ qhp_all,       // [Q, 128*128]
    const float* __restrict__ qrgb_hp_all,   // [Q, 128*128*3]
    const u8* __restrict__ qrgb_u8_all,      // [Q, 128*128*3]
    const u8* __restrict__ qlab_u8_all,      // [Q, 128*128*3]
    float* __restrict__ ws_all,              // [K, 128000] (>= 5*20736)
    float* __restrict__ out_metrics          // [K, 10]
) {
    int k = blockIdx.x;
    int tid = threadIdx.x;
    if (active_mask[k] == 0) return;

    float* om = out_metrics + (i64)k * 10;
    float vf = v128_all[k];
    if (vf < 0.35f) {
        if (tid == 0) {
            for (int i = 0; i < 10; ++i) om[i] = 0.0f;
            om[8] = 999.0f;
        }
        return;
    }

    __shared__ double s_d[256];
    __shared__ float s_all[16];
    __shared__ float s_tex[16];

    int qi = k_qi[k];
    const u8* w144_rgb = w144_rgb_all + (i64)k * (144 * 144 * 3);
    const float* qg = qg_all + (i64)qi * (128 * 128);
    const float* qhp = qhp_all + (i64)qi * (128 * 128);
    const float* qrgb_hp = qrgb_hp_all + (i64)qi * (128 * 128 * 3);
    const u8* qrgb_u8 = qrgb_u8_all + (i64)qi * (128 * 128 * 3);
    const u8* qlab_u8 = qlab_u8_all + (i64)qi * (128 * 128 * 3);

    float* ws = ws_all + (i64)k * 128000;
    float* buf_wg   = ws + 0 * 20736;
    float* buf_tmp  = ws + 1 * 20736;
    float* buf_hp0  = ws + 2 * 20736;
    float* buf_best = ws + 3 * 20736;
    float* buf_cand = ws + 4 * 20736;

    // 1) wg_full = RGB2GRAY(w144_rgb)
    for (int idx = tid; idx < 20736; idx += blockDim.x) {
        const u8* p = w144_rgb + idx * 3;
        buf_wg[idx] = rgb_to_gray_f(p[0], p[1], p[2]);
    }
    __syncthreads();

    // 2) w_hp0_full = wg_full - Gauss(15, 3.0)
    gauss_sep_144(buf_wg, buf_tmp, buf_cand, c_g15_30, 7);
    for (int idx = tid; idx < 20736; idx += blockDim.x) {
        float v = buf_wg[idx] - buf_cand[idx];
        buf_hp0[idx] = v;
        buf_best[idx] = v;
    }
    __syncthreads();

    // 3) Count masked pixels in [2..125]x[2..125], zncc_raw, hp0, q_sharp, w_sharp
    double l_cnt = 0.0;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + idx / 124, x = 2 + idx % 124;
        const u8* p = w144_rgb + ((y + 8) * 144 + (x + 8)) * 3;
        if (p[0] | p[1] | p[2]) l_cnt += 1.0;
    }
    double tot_mask_cnt = block_reduce_sum_d(l_cnt, s_d);

    float qg_std = 0.0f, wg_std = 0.0f, qhp_std = 0.0f, whp_std = 0.0f;
    float zncc_raw = zncc_box_144(qg, buf_wg, w144_rgb, 2, 126, 2, 126, 32, s_d, &qg_std, &wg_std);
    float hp0 = zncc_box_144(qhp, buf_hp0, w144_rgb, 2, 126, 2, 126, 32, s_d, &qhp_std, &whp_std);

    float q_sharp = (tot_mask_cnt >= 64.0) ? (qhp_std / fmaxf(2.0f, qg_std)) : 1.0f;
    float w_sharp = (tot_mask_cnt >= 64.0) ? (whp_std / fmaxf(2.0f, wg_std)) : 1.0f;
    float sharp_ratio = q_sharp / fmaxf(1e-4f, w_sharp);

    // 4) PSF blur search
    float best_psf = hp0;
    int best_sig_idx = 0;
    if (hp0 < 0.992f && sharp_ratio < 0.92f) {
        int n_cand = (sharp_ratio < 0.80f) ? 5 : 2;
        int cands[5] = { 1, 2, 3, 4, 5 };
        if (sharp_ratio >= 0.80f) { cands[0] = 2; cands[1] = 3; }
        for (int ci = 0; ci < n_cand; ++ci) {
            int sidx = cands[ci];
            gauss_psf_144(buf_hp0, buf_tmp, buf_cand, sidx);
            float sc = zncc_box_144(qhp, buf_cand, w144_rgb, 2, 126, 2, 126, 32, s_d, 0, 0);
            if (sc > best_psf) {
                best_psf = sc;
                best_sig_idx = sidx;
                for (int idx = tid; idx < 20736; idx += blockDim.x) {
                    buf_best[idx] = buf_cand[idx];
                }
                __syncthreads();
            }
        }
    }

    // 5) Early reject
    if (best_psf < 0.25f && zncc_raw < 0.45f) {
        if (tid == 0) {
            om[0] = zncc_raw;
            om[1] = hp0;
            om[2] = 0.0f;
            om[3] = best_psf;
            om[4] = 0.0f;
            om[5] = 0.0f;
            om[6] = 0.0f;
            om[7] = 0.0f;
            om[8] = 999.0f;
            om[9] = 0.0f;
        }
        return;
    }

    // 6) _block_metrics: 4x4 grid of 31x31 blocks + 64x64 center
    float q_std_thr = (tot_mask_cnt >= 64.0) ? fmaxf(1.5f, 0.35f * qhp_std) : 1.5f;
    int n_all = 0, n_tex = 0;
    for (int by = 0; by < 4; ++by) {
        int y0 = 2 + by * 31;
        for (int bx = 0; bx < 4; ++bx) {
            int x0 = 2 + bx * 31;
            float b_qstd = 0.0f;
            // Check block masked count >= 64
            double lb_cnt = 0.0;
            for (int idx = tid; idx < 961; idx += blockDim.x) {
                int y = y0 + idx / 31, x = x0 + idx % 31;
                const u8* p = w144_rgb + ((y + 8) * 144 + (x + 8)) * 3;
                if (p[0] | p[1] | p[2]) lb_cnt += 1.0;
            }
            double bc = block_reduce_sum_d(lb_cnt, s_d);
            if (bc >= 64.0) {
                float sc = zncc_box_144(qhp, buf_best, w144_rgb, y0, y0 + 31, x0, x0 + 31, 32, s_d, &b_qstd, 0);
                if (tid == 0) {
                    s_all[n_all] = sc;
                    if (b_qstd >= q_std_thr) s_tex[n_tex] = sc;
                }
                n_all += 1;
                if (b_qstd >= q_std_thr) n_tex += 1;
                __syncthreads();
            }
        }
    }
    float ctr_hp = zncc_box_144(qhp, buf_best, w144_rgb, 32, 96, 32, 96, 128, s_d, 0, 0);

    float loc_hp = 0.0f, min_blk_hp = 0.0f;
    if (tid == 0) {
        float* arr = (n_tex >= 4) ? s_tex : s_all;
        int n_use = (n_tex >= 4) ? n_tex : n_all;
        if (n_use > 0) {
            for (int i = 1; i < n_use; ++i) {
                float key = arr[i];
                int j = i - 1;
                while (j >= 0 && arr[j] > key) {
                    arr[j + 1] = arr[j];
                    --j;
                }
                arr[j + 1] = key;
            }
            int k25 = n_use / 4;
            if (k25 > n_use - 1) k25 = n_use - 1;
            double sp25 = 0.0;
            for (int i = 0; i <= k25; ++i) sp25 += (double)arr[i];
            loc_hp = (float)(sp25 / (double)(k25 + 1));
            int k10 = (n_use < 2) ? n_use : 2;
            double sp10 = 0.0;
            for (int i = 0; i < k10; ++i) sp10 += (double)arr[i];
            min_blk_hp = (float)(sp10 / (double)k10);
        }
        s_all[0] = loc_hp;
        s_all[1] = min_blk_hp;
    }
    __syncthreads();
    loc_hp = s_all[0];
    min_blk_hp = s_all[1];

    // 7) RGB HP (3 channels) + l1_rgb (reusing buf_wg, buf_best, buf_hp0, buf_tmp, buf_cand)
    double rgb_hp_sum = 0.0;
    double l1_rgb_sum = 0.0;
    for (int ch = 0; ch < 3; ++ch) {
        for (int idx = tid; idx < 20736; idx += blockDim.x) {
            buf_wg[idx] = (float)w144_rgb[idx * 3 + ch];
        }
        __syncthreads();
        float* wf_ptr = buf_wg;
        if (best_sig_idx > 0) {
            gauss_psf_144(buf_wg, buf_tmp, buf_best, best_sig_idx);
            wf_ptr = buf_best;
        }
        gauss_sep_144(wf_ptr, buf_tmp, buf_cand, c_g15_30, 7);
        for (int idx = tid; idx < 20736; idx += blockDim.x) {
            buf_hp0[idx] = wf_ptr[idx] - buf_cand[idx];
        }
        __syncthreads();

        double l_sq = 0.0, l_sw = 0.0, l_l1 = 0.0;
        for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
            int y = 2 + idx / 124, x = 2 + idx % 124;
            int i144 = (y + 8) * 144 + (x + 8);
            const u8* p = w144_rgb + i144 * 3;
            if (p[0] | p[1] | p[2]) {
                int i128_c = (y * 128 + x) * 3 + ch;
                l_sq += (double)qrgb_hp[i128_c];
                l_sw += (double)buf_hp0[i144];
                l_l1 += fabs((double)qrgb_u8[i128_c] - (double)wf_ptr[i144]);
            }
        }
        l1_rgb_sum += block_reduce_sum_d(l_l1, s_d);
        if (tot_mask_cnt >= 32.0) {
            double inv_c = 1.0 / tot_mask_cnt;
            double mq = block_reduce_sum_d(l_sq, s_d) * inv_c;
            double mw = block_reduce_sum_d(l_sw, s_d) * inv_c;
            double l_qq = 0.0, l_ww = 0.0, l_qw = 0.0;
            for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
                int y = 2 + idx / 124, x = 2 + idx % 124;
                int i144 = (y + 8) * 144 + (x + 8);
                const u8* p = w144_rgb + i144 * 3;
                if (p[0] | p[1] | p[2]) {
                    int i128_c = (y * 128 + x) * 3 + ch;
                    double dq = (double)qrgb_hp[i128_c] - mq;
                    double dw = (double)buf_hp0[i144] - mw;
                    l_qq += dq * dq;
                    l_ww += dw * dw;
                    l_qw += dq * dw;
                }
            }
            double qq = block_reduce_sum_d(l_qq, s_d);
            double ww = block_reduce_sum_d(l_ww, s_d);
            double qw = block_reduce_sum_d(l_qw, s_d);
            double den = sqrt(qq * ww);
            if (den > 1e-6) rgb_hp_sum += (qw / den);
        }
    }
    float rgb_hp = (float)(rgb_hp_sum / 3.0);

    // 8) LAB sim (a, b ZNCC) + l1_lab (computed on w_rgb_128 in registers -> zero extra VRAM!)
    double l_qa = 0.0, l_wa = 0.0, l_qb = 0.0, l_wb = 0.0, l_l1lab = 0.0;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + idx / 124, x = 2 + idx % 124;
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* p = w144_rgb + i144 * 3;
        if (p[0] | p[1] | p[2]) {
            float wL, wa, wb;
            rgb_to_lab_cv_u8(p[0], p[1], p[2], wL, wa, wb);
            int i128 = (y * 128 + x) * 3;
            float qL = (float)qlab_u8[i128 + 0];
            float qa = (float)qlab_u8[i128 + 1];
            float qb = (float)qlab_u8[i128 + 2];
            l_qa += (double)qa;
            l_wa += (double)wa;
            l_qb += (double)qb;
            l_wb += (double)wb;
            l_l1lab += fabs((double)qL - (double)wL) + fabs((double)qa - (double)wa) + fabs((double)qb - (double)wb);
        }
    }
    double l1_lab_sum = block_reduce_sum_d(l_l1lab, s_d);
    float lab_sim = 0.0f;
    if (tot_mask_cnt >= 32.0) {
        double inv_c = 1.0 / tot_mask_cnt;
        double mqa = block_reduce_sum_d(l_qa, s_d) * inv_c;
        double mwa = block_reduce_sum_d(l_wa, s_d) * inv_c;
        double mqb = block_reduce_sum_d(l_qb, s_d) * inv_c;
        double mwb = block_reduce_sum_d(l_wb, s_d) * inv_c;
        double l_aa = 0.0, l_wa2 = 0.0, l_qwa = 0.0;
        double l_bb = 0.0, l_wb2 = 0.0, l_qwb = 0.0;
        for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
            int y = 2 + idx / 124, x = 2 + idx % 124;
            int i144 = (y + 8) * 144 + (x + 8);
            const u8* p = w144_rgb + i144 * 3;
            if (p[0] | p[1] | p[2]) {
                float wL, wa, wb;
                rgb_to_lab_cv_u8(p[0], p[1], p[2], wL, wa, wb);
                int i128 = (y * 128 + x) * 3;
                double dqa = (double)qlab_u8[i128 + 1] - mqa;
                double dwa = (double)wa - mwa;
                double dqb = (double)qlab_u8[i128 + 2] - mqb;
                double dwb = (double)wb - mwb;
                l_aa += dqa * dqa; l_wa2 += dwa * dwa; l_qwa += dqa * dwa;
                l_bb += dqb * dqb; l_wb2 += dwb * dwb; l_qwb += dqb * dwb;
            }
        }
        double aa = block_reduce_sum_d(l_aa, s_d);
        double wa2 = block_reduce_sum_d(l_wa2, s_d);
        double qwa = block_reduce_sum_d(l_qwa, s_d);
        double bb = block_reduce_sum_d(l_bb, s_d);
        double wb2 = block_reduce_sum_d(l_wb2, s_d);
        double qwb = block_reduce_sum_d(l_qwb, s_d);
        double da = sqrt(aa * wa2);
        double db = sqrt(bb * wb2);
        double za = (da > 1e-6) ? (qwa / da) : 0.0;
        double zb = (db > 1e-6) ? (qwb / db) : 0.0;
        lab_sim = (float)(0.5 * (za + zb));
    }

    float raw_l1 = 999.0f;
    if (tot_mask_cnt >= 64.0) {
        double l1_rgb = l1_rgb_sum / (3.0 * tot_mask_cnt);
        double l1_lab = l1_lab_sum / (3.0 * tot_mask_cnt);
        raw_l1 = (float)(0.65 * l1_rgb + 0.35 * l1_lab);
    }

    if (tid == 0) {
        om[0] = zncc_raw;
        om[1] = hp0;
        om[2] = 0.0f;
        om[3] = best_psf;
        om[4] = rgb_hp;
        om[5] = lab_sim;
        om[6] = loc_hp;
        om[7] = ctr_hp;
        om[8] = raw_l1;
        om[9] = min_blk_hp;
    }
}
"""

_KERNEL_NAMES = (
    "k_coarse_prep_rg",
    "k_coarse_match_6scales",
    "k_warp_pad152_batch",
    "k_hp152_batch",
    "k_snap_trans_grid25",
    "k_apply_snap_trans",
    "k_ecc_and_warp144_batch",
    "k_ecc_blur2_batch",
    "k_score_warped_patch_batch",
)


def get_tier0b_kernels(device: torch.device) -> dict[str, ctypes.c_void_p] | None:
    try:
        return compile_kernels("tier0b_verify_v6", _TIER0B_CUDA_SRC, _KERNEL_NAMES, device)
    except Exception:
        return None


def warmup_tier0b_kernels_async(device: torch.device) -> None:
    if device.type != "cuda":
        return

    def _bg() -> None:
        try:
            get_tier0b_kernels(device)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


def _unit_norm_flat(arr: np.ndarray) -> tuple[np.ndarray, float]:
    f = arr.astype(np.float32, copy=False).reshape(-1)
    c = f - float(f.mean())
    n = float(np.linalg.norm(c))
    if n < 1e-6:
        return np.zeros_like(c), 0.0
    return (c / n).astype(np.float32, copy=False), float(f.std())


@dataclass
class GpuTier0bQueryBank:
    """Pre-uploaded query templates and ECC Jacobians on GPU (freed after Tier0)."""
    device: torch.device
    d_tpl_hp: torch.Tensor     # [Q, 5, 676] float32
    d_tpl_raw: torch.Tensor    # [Q, 5, 676] float32
    d_is_blurry: torch.Tensor  # [Q] int32
    is_blurry_np: np.ndarray   # [Q] bool
    d_qg: torch.Tensor         # [Q, 128*128] float32
    d_qhp: torch.Tensor        # [Q, 128*128] float32
    d_qg_u: torch.Tensor       # [Q, 112*112] float32
    d_qg_ok: torch.Tensor      # [Q] int32
    d_qhp_u: torch.Tensor      # [Q, 112*112] float32
    d_qhp_ok: torch.Tensor     # [Q] int32
    d_Tu0: torch.Tensor        # [Q, 12544] float32
    d_HJ0: torch.Tensor        # [Q, 4*12544] float32
    d_ok0: torch.Tensor        # [Q] int32
    d_Tu25: torch.Tensor       # [Q, 12544] float32
    d_HJ25: torch.Tensor       # [Q, 4*12544] float32
    d_ok25: torch.Tensor       # [Q] int32
    d_qrgb_hp: torch.Tensor    # [Q, 128*128*3] float32
    d_qrgb_u8: torch.Tensor    # [Q, 128*128*3] uint8
    d_qlab_u8: torch.Tensor    # [Q, 128*128*3] uint8


def _solve_spd_4x4(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Solve batched 4x4 SPD linear system A @ X = B in float64 via pure elementwise Cholesky."""
    a00 = A[:, 0, 0]
    a10 = A[:, 1, 0]
    a20 = A[:, 2, 0]
    a30 = A[:, 3, 0]
    a11 = A[:, 1, 1]
    a21 = A[:, 2, 1]
    a31 = A[:, 3, 1]
    a22 = A[:, 2, 2]
    a32 = A[:, 3, 2]
    a33 = A[:, 3, 3]

    l00 = a00.clamp(min=1e-18).sqrt()
    l10 = a10 / l00
    l20 = a20 / l00
    l30 = a30 / l00
    l11 = (a11 - l10 * l10).clamp(min=1e-18).sqrt()
    l21 = (a21 - l20 * l10) / l11
    l31 = (a31 - l30 * l10) / l11
    l22 = (a22 - l20 * l20 - l21 * l21).clamp(min=1e-18).sqrt()
    l32 = (a32 - l30 * l20 - l31 * l21) / l22
    l33 = (a33 - l30 * l30 - l31 * l31 - l32 * l32).clamp(min=1e-18).sqrt()

    y0 = B[:, 0, :] / l00.unsqueeze(1)
    y1 = (B[:, 1, :] - l10.unsqueeze(1) * y0) / l11.unsqueeze(1)
    y2 = (B[:, 2, :] - l20.unsqueeze(1) * y0 - l21.unsqueeze(1) * y1) / l22.unsqueeze(1)
    y3 = (B[:, 3, :] - l30.unsqueeze(1) * y0 - l31.unsqueeze(1) * y1 - l32.unsqueeze(1) * y2) / l33.unsqueeze(1)

    x3 = y3 / l33.unsqueeze(1)
    x2 = (y2 - l32.unsqueeze(1) * x3) / l22.unsqueeze(1)
    x1 = (y1 - l21.unsqueeze(1) * x2 - l31.unsqueeze(1) * x3) / l11.unsqueeze(1)
    x0 = (y0 - l10.unsqueeze(1) * x1 - l20.unsqueeze(1) * x2 - l30.unsqueeze(1) * x3) / l00.unsqueeze(1)
    return torch.stack((x0, x1, x2, x3), dim=1)


def _build_ecc_lvls_gpu(
    d_qhp_2d: torch.Tensor,  # [Q, 1, 128, 128] float32
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU computation of _build_ecc_lvl(q_hp, 0.0) & (q_hp, 2.5) for all Q queries (~3ms!)."""
    import torch.nn.functional as F

    nq = int(d_qhp_2d.shape[0])
    # Exact OpenCV CV_32F 21-tap sigma=2.5 Gaussian kernel
    g21 = torch.tensor(
        [
            0.00005353, 0.00024477, 0.00095366, 0.00316626, 0.00895802,
            0.02159690, 0.04436938, 0.07767626, 0.11587936, 0.14731154,
            0.15958068, 0.14731154, 0.11587936, 0.07767626, 0.04436938,
            0.02159690, 0.00895802, 0.00316626, 0.00095366, 0.00024477,
            0.00005353,
        ],
        device=device,
        dtype=torch.float32,
    )
    h_pad = F.pad(d_qhp_2d, (10, 10, 0, 0), mode="reflect")
    qhp_h = (h_pad.unfold(3, 21, 1) * g21).sum(dim=-1)
    v_pad = F.pad(qhp_h, (0, 0, 10, 10), mode="reflect")
    d_qhp_25 = (v_pad.unfold(2, 21, 1) * g21).sum(dim=-1)

    yy, xx = torch.meshgrid(
        torch.arange(112, device=device, dtype=torch.float32),
        torch.arange(112, device=device, dtype=torch.float32),
        indexing="ij",
    )
    u_vec = (xx - 55.5).reshape(1, 12544)
    v_vec = (yy - 55.5).reshape(1, 12544)
    eye4_id = torch.eye(4, device=device, dtype=torch.float64).unsqueeze(0).expand(nq, 4, 4)

    def _one_lvl(img_4d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = img_4d[:, :, 8:-8, 8:-8].float()  # [Q, 1, 112, 112]
        T = T - T.mean(dim=(2, 3), keepdim=True)
        tn = T.reshape(nq, -1).pow(2).sum(dim=1, dtype=torch.float64).sqrt().float()  # [Q]
        ok = (tn >= 1e-6).to(torch.int32)
        T_u = T / tn.clamp(min=1e-6).view(nq, 1, 1, 1)
        T_pad = F.pad(T_u, (1, 1, 1, 1), mode="reflect")
        gx = (
            -T_pad[:, :, :-2, :-2]
            + T_pad[:, :, :-2, 2:]
            - 2.0 * T_pad[:, :, 1:-1, :-2]
            + 2.0 * T_pad[:, :, 1:-1, 2:]
            - T_pad[:, :, 2:, :-2]
            + T_pad[:, :, 2:, 2:]
        ).reshape(nq, 12544) * 0.125
        gy = (
            -T_pad[:, :, :-2, :-2]
            - 2.0 * T_pad[:, :, :-2, 1:-1]
            - T_pad[:, :, :-2, 2:]
            + T_pad[:, :, 2:, :-2]
            + 2.0 * T_pad[:, :, 2:, 1:-1]
            + T_pad[:, :, 2:, 2:]
        ).reshape(nq, 12544) * 0.125
        js = (gx, gy, u_vec * gx + v_vec * gy, -v_vec * gx + u_vec * gy)
        Hess = torch.zeros((nq, 4, 4), device=device, dtype=torch.float64)
        for a in range(4):
            Hess[:, a, a] = (js[a] * js[a]).sum(dim=1, dtype=torch.float64) + 1e-6
            for b in range(a + 1, 4):
                v = (js[a] * js[b]).sum(dim=1, dtype=torch.float64)
                Hess[:, a, b] = v
                Hess[:, b, a] = v
        H_inv = _solve_spd_4x4(Hess, eye4_id).float()  # [Q, 4, 4]
        JT = torch.stack(js, dim=1)  # [Q, 4, 12544] float32
        H_inv_JT = torch.bmm(H_inv, JT).reshape(nq, 50176).contiguous()
        T_u32 = T_u.reshape(nq, 12544).contiguous()
        return T_u32, H_inv_JT, ok

    Tu0, HJ0, ok0 = _one_lvl(d_qhp_2d)
    Tu25, HJ25, ok25 = _one_lvl(d_qhp_25)
    return Tu0, HJ0, ok0, Tu25, HJ25, ok25


def build_gpu_query_bank(
    q_photo: Sequence[tuple],
    q_tpls: Sequence[tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]],
    build_ecc_lvl_fn,
    device: torch.device,
    pool=None,
) -> GpuTier0bQueryBank:
    nq = len(q_photo)
    tpl_hp = np.empty((nq, 5, 26, 26), dtype=np.float32)
    tpl_raw = np.empty((nq, 5, 26, 26), dtype=np.float32)
    is_blurry = np.empty((nq,), dtype=np.int32)
    qg_all = np.empty((nq, 128, 128), dtype=np.float32)
    qhp_all = np.empty((nq, 128, 128), dtype=np.float32)
    qrgb_hp_all = np.empty((nq, 128, 128, 3), dtype=np.float32)
    qrgb_u8_all = np.empty((nq, 128, 128, 3), dtype=np.uint8)
    qlab_u8_all = np.empty((nq, 128, 128, 3), dtype=np.uint8)

    def _fill_slice(a: int, b: int) -> None:
        for qi in range(a, b):
            qt = q_tpls[qi]
            is_blurry[qi] = 1 if qt[0] else 0
            tl = qt[1]
            for ti in range(5):
                tpl_hp[qi, ti] = tl[ti][1]
                tpl_raw[qi, ti] = tl[ti][2]
            qp = q_photo[qi]
            qg_all[qi] = qp[0]
            qhp_all[qi] = qp[1]
            qrgb_hp_all[qi] = qp[2]
            qrgb_u8_all[qi] = qp[10]
            qlab_u8_all[qi] = qp[11]

    if pool is not None and nq >= 32:
        n_sh = min(8, max(2, nq // 24))
        step_q = (nq + n_sh - 1) // n_sh
        futs_qb = [pool.submit(_fill_slice, s0, min(nq, s0 + step_q)) for s0 in range(0, nq, step_q)]
        for f_qb in futs_qb:
            f_qb.result()
    else:
        _fill_slice(0, nq)

    d_thp = torch.from_numpy(tpl_hp).to(device, non_blocking=True).reshape(nq, 5, 676)
    d_thp = d_thp - d_thp.mean(dim=2, keepdim=True)
    d_thp_n = d_thp.pow(2).sum(dim=2, keepdim=True).sqrt()
    d_thp = torch.where(d_thp_n >= 1e-6, d_thp / d_thp_n.clamp(min=1e-6), torch.zeros_like(d_thp)).contiguous()

    d_traw = torch.from_numpy(tpl_raw).to(device, non_blocking=True).reshape(nq, 5, 676)
    d_traw = d_traw - d_traw.mean(dim=2, keepdim=True)
    d_traw_n = d_traw.pow(2).sum(dim=2, keepdim=True).sqrt()
    d_traw = torch.where(d_traw_n >= 1e-6, d_traw / d_traw_n.clamp(min=1e-6), torch.zeros_like(d_traw)).contiguous()

    d_qg_2d = torch.from_numpy(qg_all).to(device, non_blocking=True)  # [Q, 128, 128]
    d_qhp_2d = torch.from_numpy(qhp_all).to(device, non_blocking=True)  # [Q, 128, 128]

    qg_in = d_qg_2d[:, 8:-8, 8:-8].reshape(nq, 12544)
    qg_c = qg_in - qg_in.mean(dim=1, keepdim=True)
    qg_n = qg_c.pow(2).sum(dim=1, keepdim=True).sqrt()
    d_qg_u = torch.where(qg_n >= 1e-6, qg_c / qg_n.clamp(min=1e-6), torch.zeros_like(qg_c)).contiguous()
    d_qg_ok = (qg_n.squeeze(1) / math.sqrt(12544.0) >= 2.0).to(torch.int32)

    qhp_in = d_qhp_2d[:, 8:-8, 8:-8].reshape(nq, 12544)
    qhp_c = qhp_in - qhp_in.mean(dim=1, keepdim=True)
    qhp_n = qhp_c.pow(2).sum(dim=1, keepdim=True).sqrt()
    d_qhp_u = torch.where(qhp_n >= 1e-6, qhp_c / qhp_n.clamp(min=1e-6), torch.zeros_like(qhp_c)).contiguous()
    d_qhp_ok = (qhp_n.squeeze(1) / math.sqrt(12544.0) >= 0.35).to(torch.int32)

    d_Tu0, d_HJ0, d_ok0, d_Tu25, d_HJ25, d_ok25 = _build_ecc_lvls_gpu(d_qhp_2d.unsqueeze(1), device)

    return GpuTier0bQueryBank(
        device=device,
        d_tpl_hp=d_thp,
        d_tpl_raw=d_traw,
        d_is_blurry=torch.from_numpy(is_blurry).to(device, non_blocking=True),
        is_blurry_np=is_blurry.astype(bool),
        d_qg=d_qg_2d.reshape(nq, 16384).contiguous(),
        d_qhp=d_qhp_2d.reshape(nq, 16384).contiguous(),
        d_qg_u=d_qg_u,
        d_qg_ok=d_qg_ok,
        d_qhp_u=d_qhp_u,
        d_qhp_ok=d_qhp_ok,
        d_Tu0=d_Tu0,
        d_HJ0=d_HJ0,
        d_ok0=d_ok0,
        d_Tu25=d_Tu25,
        d_HJ25=d_HJ25,
        d_ok25=d_ok25,
        d_qrgb_hp=torch.from_numpy(qrgb_hp_all).to(device, non_blocking=True).reshape(nq, 128 * 128 * 3).contiguous(),
        d_qrgb_u8=torch.from_numpy(qrgb_u8_all).to(device, non_blocking=True).reshape(nq, 128 * 128 * 3).contiguous(),
        d_qlab_u8=torch.from_numpy(qlab_u8_all).to(device, non_blocking=True).reshape(nq, 128 * 128 * 3).contiguous(),
    )


def run_coarse_snap_gpu(
    d_out_rgbs: torch.Tensor,
    d_roi_rgb_off: torch.Tensor,
    d_roi_rw: torch.Tensor,
    d_roi_rh: torch.Tensor,
    qbank: GpuTier0bQueryBank,
    pair_roi_id: np.ndarray,
    pair_qi: np.ndarray,
    pair_cx_rel: np.ndarray,
    pair_cy_rel: np.ndarray,
    pair_sc: np.ndarray,
    pair_ang: np.ndarray,
    ecc_mode: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Batch _coarse_scale_angle_snap on GPU-resident decoded ROIs.

    Returns (best_cc, cx_g_rel, cy_g_rel, sc_g, ccw_g) numpy float32 arrays of length P.
    """
    n_p = len(pair_qi)
    if n_p == 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z, z, z, z
    dev = qbank.device
    kernels = get_tier0b_kernels(dev)
    if kernels is None:
        return None

    d_p_roi = torch.from_numpy(pair_roi_id.astype(np.int32, copy=False)).to(dev, non_blocking=True)
    d_p_qi = torch.from_numpy(pair_qi.astype(np.int32, copy=False)).to(dev, non_blocking=True)
    d_p_cx = torch.from_numpy(pair_cx_rel.astype(np.float32, copy=False)).to(dev, non_blocking=True)
    d_p_cy = torch.from_numpy(pair_cy_rel.astype(np.float32, copy=False)).to(dev, non_blocking=True)
    d_p_sc = torch.from_numpy(pair_sc.astype(np.float32, copy=False)).to(dev, non_blocking=True)
    d_p_ang = torch.from_numpy(pair_ang.astype(np.float32, copy=False)).to(dev, non_blocking=True)

    d_rg = torch.empty((n_p, 96 * 96), device=dev, dtype=torch.float32)
    d_valid = torch.empty((n_p,), device=dev, dtype=torch.int32)
    d_side = torch.empty((n_p,), device=dev, dtype=torch.int32)

    launch_kernel(
        kernels["k_coarse_prep_rg"],
        (n_p, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_out_rgbs.data_ptr()),
            ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
            ctypes.c_void_p(d_roi_rw.data_ptr()),
            ctypes.c_void_p(d_roi_rh.data_ptr()),
            ctypes.c_void_p(d_p_roi.data_ptr()),
            ctypes.c_void_p(d_p_cx.data_ptr()),
            ctypes.c_void_p(d_p_cy.data_ptr()),
            ctypes.c_void_p(d_p_sc.data_ptr()),
            ctypes.c_void_p(d_p_ang.data_ptr()),
            ctypes.c_void_p(d_rg.data_ptr()),
            ctypes.c_void_p(d_valid.data_ptr()),
            ctypes.c_void_p(d_side.data_ptr()),
        ),
        dev,
    )

    d_cc_z = torch.empty((n_p, 6), device=dev, dtype=torch.float32)
    d_loc_z = torch.empty((n_p, 6), device=dev, dtype=torch.int32)
    d_cc_r5 = torch.empty((n_p, 6), device=dev, dtype=torch.float32)
    d_loc_r5 = torch.empty((n_p, 6), device=dev, dtype=torch.int32)
    d_da_r5 = torch.empty((n_p, 6), device=dev, dtype=torch.int32)
    d_cc_all = torch.empty((n_p, 6), device=dev, dtype=torch.float32)
    d_loc_all = torch.empty((n_p, 6), device=dev, dtype=torch.int32)
    d_da_all = torch.empty((n_p, 6), device=dev, dtype=torch.int32)
    d_outs = torch.empty((n_p, 6), device=dev, dtype=torch.int32)

    launch_kernel(
        kernels["k_coarse_match_6scales"],
        (6, n_p, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_rg.data_ptr()),
            ctypes.c_void_p(d_valid.data_ptr()),
            ctypes.c_void_p(d_side.data_ptr()),
            ctypes.c_void_p(d_p_qi.data_ptr()),
            ctypes.c_void_p(d_p_sc.data_ptr()),
            ctypes.c_void_p(qbank.d_tpl_hp.data_ptr()),
            ctypes.c_void_p(qbank.d_tpl_raw.data_ptr()),
            ctypes.c_void_p(qbank.d_is_blurry.data_ptr()),
            ctypes.c_void_p(d_cc_z.data_ptr()),
            ctypes.c_void_p(d_loc_z.data_ptr()),
            ctypes.c_void_p(d_cc_r5.data_ptr()),
            ctypes.c_void_p(d_loc_r5.data_ptr()),
            ctypes.c_void_p(d_da_r5.data_ptr()),
            ctypes.c_void_p(d_cc_all.data_ptr()),
            ctypes.c_void_p(d_loc_all.data_ptr()),
            ctypes.c_void_p(d_da_all.data_ptr()),
            ctypes.c_void_p(d_outs.data_ptr()),
        ),
        dev,
    )
    del d_rg

    cc_z = d_cc_z.cpu().numpy()
    loc_z = d_loc_z.cpu().numpy()
    cc_r5 = d_cc_r5.cpu().numpy()
    loc_r5 = d_loc_r5.cpu().numpy()
    da_r5 = d_da_r5.cpu().numpy()
    cc_all = d_cc_all.cpu().numpy()
    loc_all = d_loc_all.cpu().numpy()
    da_all = d_da_all.cpu().numpy()
    outs_np = d_outs.cpu().numpy()
    valid_np = d_valid.cpu().numpy()
    side_np = d_side.cpu().numpy()

    sm6 = (0.78, 0.88, 0.96, 1.04, 1.14, 1.26)
    da5 = (-10.0, -5.0, 0.0, 5.0, 10.0)
    fast_cs_thr = 0.88 if ecc_mode == 2 else 0.82

    best_cc = np.zeros((n_p,), dtype=np.float32)
    cx_g = pair_cx_rel.astype(np.float32).copy()
    cy_g = pair_cy_rel.astype(np.float32).copy()
    sc_g = pair_sc.astype(np.float32).copy()
    ccw_g = np.zeros((n_p,), dtype=np.float32)

    for p in range(n_p):
        if valid_np[p] == 0:
            continue
        k90 = int(round(float(pair_ang[p]) / 90.0)) % 4
        base_ccw = (0.0, -90.0, 180.0, 90.0)[k90]
        ccw_g[p] = base_ccw
        side_f = float(side_np[p])
        bz_i = int(np.argmax(cc_z[p]))
        bz_v = float(cc_z[p, bz_i])
        if ecc_mode != 1 and bz_v >= fast_cs_thr and outs_np[p, bz_i] > 0:
            if float(cc_r5[p, bz_i]) > bz_v:
                s_sel = bz_i
                b_v = float(cc_r5[p, bz_i])
                b_loc = int(loc_r5[p, bz_i])
                b_da = da5[int(da_r5[p, bz_i])]
            else:
                s_sel = bz_i
                b_v = bz_v
                b_loc = int(loc_z[p, bz_i])
                b_da = 0.0
        else:
            s_sel = int(np.argmax(cc_all[p]))
            b_v = float(cc_all[p, s_sel])
            b_loc = int(loc_all[p, s_sel])
            b_da = da5[int(da_all[p, s_sel])]
        out_s = int(outs_np[p, s_sel])
        if out_s <= 0 or b_v <= -1.0:
            continue
        gdim = out_s - 25
        ml_y = b_loc // gdim
        ml_x = b_loc - ml_y * gdim
        rcx = (float(ml_x) + 13.0) * (side_f / float(out_s)) - 0.5 * side_f
        rcy = (float(ml_y) + 13.0) * (side_f / float(out_s)) - 0.5 * side_f
        if k90 == 0:
            dx, dy = rcx, rcy
        elif k90 == 1:
            dx, dy = -rcy, rcx
        elif k90 == 2:
            dx, dy = -rcx, -rcy
        else:
            dx, dy = rcy, -rcx
        best_cc[p] = b_v
        cx_g[p] = float(pair_cx_rel[p]) + dx
        cy_g[p] = float(pair_cy_rel[p]) + dy
        sc_g[p] = max(80.0, min(600.0, float(pair_sc[p]) * sm6[s_sel]))
        ccw_g[p] = base_ccw + b_da

    return best_cc, cx_g, cy_g, sc_g, ccw_g


def run_coarse_snap_small_gpu(
    gpu_smalls_by_j: dict[int, torch.Tensor],
    img_dims: Sequence[tuple[int, int]],
    qbank: GpuTier0bQueryBank,
    pairs: Sequence[tuple[int, int]],
    pk_xy_s: np.ndarray,
) -> np.ndarray | None:
    """Batch _coarse_snap_small on GPU-resident 1/8-scale images for Tier0b p2_prefilter (~2ms!).

    Returns float32 array `best_cc[len(pairs)]` (or None if kernels unavailable).
    """
    n_p = len(pairs)
    if n_p == 0:
        return np.zeros((0,), dtype=np.float32)
    dev = qbank.device
    kernels = get_tier0b_kernels(dev)
    if kernels is None:
        return None

    uniq_js = sorted({jj for _, jj in pairs if jj in gpu_smalls_by_j})
    if not uniq_js:
        return None
    j_to_rid = {jj: idx for idx, jj in enumerate(uniq_js)}
    flats: list[torch.Tensor] = []
    offs = np.zeros((len(uniq_js),), dtype=np.int64)
    rws = np.zeros((len(uniq_js),), dtype=np.int32)
    rhs = np.zeros((len(uniq_js),), dtype=np.int32)
    cur_off = 0
    for idx, jj in enumerate(uniq_js):
        t = gpu_smalls_by_j[jj].contiguous()
        hs, ws = int(t.shape[0]), int(t.shape[1])
        offs[idx] = cur_off
        rws[idx] = ws
        rhs[idx] = hs
        f = t.reshape(-1)
        flats.append(f)
        cur_off += int(f.numel())
    d_rgbs = torch.cat(flats, dim=0)
    d_offs = torch.from_numpy(offs).to(dev, non_blocking=True)
    d_rws = torch.from_numpy(rws).to(dev, non_blocking=True)
    d_rhs = torch.from_numpy(rhs).to(dev, non_blocking=True)

    p_roi = np.empty((n_p,), dtype=np.int32)
    p_qi = np.empty((n_p,), dtype=np.int32)
    p_cx = np.empty((n_p,), dtype=np.float32)
    p_cy = np.empty((n_p,), dtype=np.float32)
    p_sc = np.empty((n_p,), dtype=np.float32)
    p_ang = np.empty((n_p,), dtype=np.float32)
    valid_mask = np.ones((n_p,), dtype=bool)
    for k_i, (qi_f, jj_f) in enumerate(pairs):
        rid = j_to_rid.get(jj_f, -1)
        if rid < 0:
            valid_mask[k_i] = False
            p_roi[k_i] = 0
            p_qi[k_i] = qi_f
            p_cx[k_i] = p_cy[k_i] = p_sc[k_i] = p_ang[k_i] = 0.0
            continue
        w_o, h_o = img_dims[jj_f]
        ws, hs = int(rws[rid]), int(rhs[rid])
        sx_s = float(ws) / float(max(1, w_o))
        sy_s = float(hs) / float(max(1, h_o))
        s_avg = 0.5 * (sx_s + sy_s)
        cx_f, cy_f, sc_f, ang_f = map(float, pk_xy_s[qi_f, jj_f, 0])
        p_roi[k_i] = rid
        p_qi[k_i] = qi_f
        p_cx[k_i] = cx_f * sx_s
        p_cy[k_i] = cy_f * sy_s
        p_sc[k_i] = sc_f * s_avg
        p_ang[k_i] = ang_f

    res = run_coarse_snap_gpu(
        d_rgbs, d_offs, d_rws, d_rhs, qbank,
        p_roi, p_qi, p_cx, p_cy, p_sc, p_ang,
        ecc_mode=1,  # always evaluate full 6x5 grid (matches _coarse_snap_small max over all templates!)
    )
    if res is None:
        return None
    best_cc = res[0]
    best_cc[~valid_mask] = 1.0  # missing GPU smalls8 -> conservatively keep pair
    return best_cc


def run_snap_ecc_warp_gpu(
    d_out_rgbs: torch.Tensor,
    d_roi_rgb_off: torch.Tensor,
    d_roi_rw: torch.Tensor,
    d_roi_rh: torch.Tensor,
    qbank: GpuTier0bQueryBank,
    k_roi_id: np.ndarray,
    k_qi: np.ndarray,
    k_best_cc: np.ndarray,
    k_cx_g: np.ndarray,
    k_cy_g: np.ndarray,
    k_sc_g: np.ndarray,
    k_ccw_g: np.ndarray,
    k_has_direct: np.ndarray,
    ecc_mode: int = 0,
    chunk_k: int | None = None,
    score_on_gpu: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray | None] | None:
    """Batch _snap_translation_homography + _snap_translation_hp + pre-ECC gate + _refine_sim2_ecc + 144x144 RGB warp.

    When score_on_gpu=True, also runs k_score_warped_patch_batch on GPU for both primary and blur2 patches,
    resolves primary-vs-blur2 in VRAM, and returns compact w128_out[K,128,128,3] + metrics_out[K,10].
    Returns (alive_np[K], H_cur_np[K,3,3], w_out, v128_np[K], b2_results, metrics_out_or_None).
    """
    n_k = len(k_qi)
    if n_k == 0:
        w_res = 128 if score_on_gpu else 144
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, 3, 3), dtype=np.float64),
            np.zeros((0, w_res, w_res, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
            {},
            np.zeros((0, 10), dtype=np.float32) if score_on_gpu else None,
        )
    dev = qbank.device
    if chunk_k is None or chunk_k <= 0:
        chunk_k = 512 if is_high_vram(dev) else 128
    kernels = get_tier0b_kernels(dev)
    if kernels is None:
        return None

    # Build initial similarity H matrices on CPU (vectorized, ~0.05ms)
    rads = np.deg2rad(k_ccw_g.astype(np.float64))
    c_a = np.cos(rads)
    s_a = np.sin(rads)
    inv_sc = 128.0 / np.maximum(16.0, k_sc_g.astype(np.float64))
    a00 = c_a * inv_sc
    a01 = -s_a * inv_sc
    a10 = s_a * inv_sc
    a11 = c_a * inv_sc
    cx_m = k_cx_g.astype(np.float64) - 0.5
    cy_m = k_cy_g.astype(np.float64) - 0.5
    tx = 63.5 - a00 * cx_m - a01 * cy_m
    ty = 63.5 - a10 * cx_m - a11 * cy_m
    H_all = np.zeros((n_k, 9), dtype=np.float64)
    H_all[:, 0] = a00
    H_all[:, 1] = a01
    H_all[:, 2] = tx
    H_all[:, 3] = a10
    H_all[:, 4] = a11
    H_all[:, 5] = ty
    H_all[:, 8] = 1.0

    alive_out = np.zeros((n_k,), dtype=np.int32)
    H_cur_out = np.zeros((n_k, 3, 3), dtype=np.float64)
    H_init_out = np.zeros((n_k, 3, 3), dtype=np.float64)
    w_out = np.empty((n_k, 128 if score_on_gpu else 144, 128 if score_on_gpu else 144, 3), dtype=np.uint8)
    v128_out = np.zeros((n_k,), dtype=np.float32)
    hp0_out = np.zeros((n_k,), dtype=np.float32)
    zncc0_out = np.zeros((n_k,), dtype=np.float32)
    need_b2_out = np.zeros((n_k,), dtype=np.int32)
    metrics_out = np.zeros((n_k, 10), dtype=np.float32) if score_on_gpu else None
    if metrics_out is not None:
        metrics_out[:, 8] = 999.0

    for s0 in range(0, n_k, chunk_k):
        s1 = min(n_k, s0 + chunk_k)
        ck = s1 - s0
        d_roi_c = torch.from_numpy(k_roi_id[s0:s1].astype(np.int32, copy=False)).to(dev, non_blocking=True)
        d_qi_c = torch.from_numpy(k_qi[s0:s1].astype(np.int32, copy=False)).to(dev, non_blocking=True)
        d_cc_c = torch.from_numpy(k_best_cc[s0:s1].astype(np.float32, copy=False)).to(dev, non_blocking=True)
        d_dir_c = torch.from_numpy(k_has_direct[s0:s1].astype(np.int32, copy=False)).to(dev, non_blocking=True)
        d_H = torch.from_numpy(H_all[s0:s1]).to(dev, non_blocking=True)
        d_H_init = torch.empty((ck, 9), device=dev, dtype=torch.float64)

        d_pad152 = torch.empty((ck, 152 * 152), device=dev, dtype=torch.float32)
        d_tmp152 = torch.empty((ck, 152 * 152), device=dev, dtype=torch.float32)
        d_hp152 = torch.empty((ck, 152 * 152), device=dev, dtype=torch.float32)
        d_ok = torch.empty((ck,), device=dev, dtype=torch.int32)
        d_scores = torch.empty((ck, 625), device=dev, dtype=torch.float32)
        d_snapped = torch.zeros((ck,), device=dev, dtype=torch.int32)

        launch_kernel(
            kernels["k_warp_pad152_batch"],
            (ck, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_out_rgbs.data_ptr()),
                ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
                ctypes.c_void_p(d_roi_rw.data_ptr()),
                ctypes.c_void_p(d_roi_rh.data_ptr()),
                ctypes.c_void_p(d_roi_c.data_ptr()),
                ctypes.c_void_p(d_H.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(d_pad152.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
            ),
            dev,
        )
        launch_kernel(
            kernels["k_snap_trans_grid25"],
            (25, ck, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_pad152.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
                ctypes.c_void_p(d_qi_c.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(qbank.d_qg_u.data_ptr()),
                ctypes.c_void_p(qbank.d_qg_ok.data_ptr()),
                ctypes.c_void_p(d_scores.data_ptr()),
            ),
            dev,
        )
        launch_kernel(
            kernels["k_apply_snap_trans"],
            (ck, 1, 1),
            (1, 1, 1),
            (
                ctypes.c_void_p(d_scores.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_float(0.25),
                ctypes.c_void_p(d_H.data_ptr()),
                ctypes.c_void_p(d_snapped.data_ptr()),
            ),
            dev,
        )

        d_is_b = qbank.d_is_blurry.index_select(0, d_qi_c.long())
        d_skip_hp = ((d_is_b == 0) & (d_snapped != 0)).to(torch.int32)
        d_skip_rewarp = ((d_is_b == 0) | (d_snapped == 0)).to(torch.int32)

        launch_kernel(
            kernels["k_warp_pad152_batch"],
            (ck, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_out_rgbs.data_ptr()),
                ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
                ctypes.c_void_p(d_roi_rw.data_ptr()),
                ctypes.c_void_p(d_roi_rh.data_ptr()),
                ctypes.c_void_p(d_roi_c.data_ptr()),
                ctypes.c_void_p(d_H.data_ptr()),
                ctypes.c_void_p(d_skip_rewarp.data_ptr()),
                ctypes.c_void_p(d_pad152.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
            ),
            dev,
        )
        launch_kernel(
            kernels["k_hp152_batch"],
            (ck, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_pad152.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
                ctypes.c_void_p(d_tmp152.data_ptr()),
                ctypes.c_void_p(d_hp152.data_ptr()),
            ),
            dev,
        )
        launch_kernel(
            kernels["k_snap_trans_grid25"],
            (25, ck, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_hp152.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
                ctypes.c_void_p(d_qi_c.data_ptr()),
                ctypes.c_void_p(d_skip_hp.data_ptr()),
                ctypes.c_void_p(qbank.d_qhp_u.data_ptr()),
                ctypes.c_void_p(qbank.d_qhp_ok.data_ptr()),
                ctypes.c_void_p(d_scores.data_ptr()),
            ),
            dev,
        )
        launch_kernel(
            kernels["k_apply_snap_trans"],
            (ck, 1, 1),
            (1, 1, 1),
            (
                ctypes.c_void_p(d_scores.data_ptr()),
                ctypes.c_void_p(d_ok.data_ptr()),
                ctypes.c_void_p(d_skip_hp.data_ptr()),
                ctypes.c_float(0.22),
                ctypes.c_void_p(d_H.data_ptr()),
                ctypes.c_void_p(0),
            ),
            dev,
        )
        del d_pad152, d_tmp152, d_hp152, d_scores, d_snapped, d_is_b, d_skip_hp, d_skip_rewarp

        d_ws = torch.empty((ck, 128000), device=dev, dtype=torch.float32)
        d_w144 = torch.empty((ck, 144, 144, 3), device=dev, dtype=torch.uint8)
        d_v128 = torch.empty((ck,), device=dev, dtype=torch.float32)
        d_alive = torch.empty((ck,), device=dev, dtype=torch.int32)
        d_hp0 = torch.empty((ck,), device=dev, dtype=torch.float32)
        d_zncc = torch.empty((ck,), device=dev, dtype=torch.float32)
        d_need_b2 = torch.empty((ck,), device=dev, dtype=torch.int32)

        launch_kernel(
            kernels["k_ecc_and_warp144_batch"],
            (ck, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_out_rgbs.data_ptr()),
                ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
                ctypes.c_void_p(d_roi_rw.data_ptr()),
                ctypes.c_void_p(d_roi_rh.data_ptr()),
                ctypes.c_void_p(d_roi_c.data_ptr()),
                ctypes.c_void_p(d_qi_c.data_ptr()),
                ctypes.c_void_p(d_cc_c.data_ptr()),
                ctypes.c_void_p(d_dir_c.data_ptr()),
                ctypes.c_void_p(qbank.d_qg.data_ptr()),
                ctypes.c_void_p(qbank.d_qhp.data_ptr()),
                ctypes.c_void_p(qbank.d_Tu0.data_ptr()),
                ctypes.c_void_p(qbank.d_HJ0.data_ptr()),
                ctypes.c_void_p(qbank.d_ok0.data_ptr()),
                ctypes.c_void_p(qbank.d_Tu25.data_ptr()),
                ctypes.c_void_p(qbank.d_HJ25.data_ptr()),
                ctypes.c_void_p(qbank.d_ok25.data_ptr()),
                ctypes.c_int(int(ecc_mode)),
                ctypes.c_void_p(d_H.data_ptr()),
                ctypes.c_void_p(d_H_init.data_ptr()),
                ctypes.c_void_p(d_ws.data_ptr()),
                ctypes.c_void_p(d_w144.data_ptr()),
                ctypes.c_void_p(d_v128.data_ptr()),
                ctypes.c_void_p(d_alive.data_ptr()),
                ctypes.c_void_p(d_hp0.data_ptr()),
                ctypes.c_void_p(d_zncc.data_ptr()),
                ctypes.c_void_p(d_need_b2.data_ptr()),
            ),
            dev,
        )
        if score_on_gpu:
            d_is_b2 = qbank.d_is_blurry.index_select(0, d_qi_c.long())
            d_nb2_eff = ((d_v128 >= 0.50) & (d_hp0 < 0.90) & ((d_need_b2 != 0) | (d_is_b2 != 0))).to(torch.int32)
            d_alive_eff = ((d_alive != 0) | (d_nb2_eff != 0)).to(torch.int32)
            d_metrics = torch.zeros((ck, 10), device=dev, dtype=torch.float32)
            d_metrics[:, 8] = 999.0
            launch_kernel(
                kernels["k_score_warped_patch_batch"],
                (ck, 1, 1),
                (256, 1, 1),
                (
                    ctypes.c_void_p(d_w144.data_ptr()),
                    ctypes.c_void_p(d_v128.data_ptr()),
                    ctypes.c_void_p(d_qi_c.data_ptr()),
                    ctypes.c_void_p(d_alive_eff.data_ptr()),
                    ctypes.c_void_p(qbank.d_qg.data_ptr()),
                    ctypes.c_void_p(qbank.d_qhp.data_ptr()),
                    ctypes.c_void_p(qbank.d_qrgb_hp.data_ptr()),
                    ctypes.c_void_p(qbank.d_qrgb_u8.data_ptr()),
                    ctypes.c_void_p(qbank.d_qlab_u8.data_ptr()),
                    ctypes.c_void_p(d_ws.data_ptr()),
                    ctypes.c_void_p(d_metrics.data_ptr()),
                ),
                dev,
            )
            del d_ws, d_is_b2
            alive_c = d_alive_eff.cpu().numpy()
            nb2_c = d_nb2_eff.cpu().numpy()
            v128_c = d_v128.cpu().numpy()
            hp0_c = d_hp0.cpu().numpy()
            m_c = d_metrics.cpu().numpy()
            assert metrics_out is not None
            metrics_out[s0:s1] = m_c
            alive_out[s0:s1] = alive_c
            H_cur_out[s0:s1] = d_H.cpu().numpy().reshape(ck, 3, 3)
            H_init_out[s0:s1] = d_H_init.cpu().numpy().reshape(ck, 3, 3)
            # Only D2H compact 128x128x3 w128 for viable alive rows!
            need_w_mask = (alive_c != 0) & ((m_c[:, 3] >= 0.20) | (m_c[:, 0] >= 0.45))
            if need_w_mask.any():
                idx_w = np.flatnonzero(need_w_mask)
                d_idx_w = torch.from_numpy(idx_w.astype(np.int64)).to(dev, non_blocking=True)
                w_sub = d_w144.index_select(0, d_idx_w)[:, 8:136, 8:136, :].contiguous().cpu().numpy()
                w_out[s0 + idx_w] = w_sub
            v128_out[s0:s1] = v128_c
            hp0_out[s0:s1] = hp0_c
            zncc0_out[s0:s1] = d_zncc.cpu().numpy()
            need_b2_out[s0:s1] = nb2_c
        else:
            del d_ws

            alive_c = d_alive.cpu().numpy()
            v128_c = d_v128.cpu().numpy()
            hp0_c = d_hp0.cpu().numpy()
            nb2_c = d_need_b2.cpu().numpy()
            # Blurry queries with v128 >= 0.50 and hp0 < 0.90 also run blur2
            qi_c_np = k_qi[s0:s1]
            is_b_np = qbank.is_blurry_np[qi_c_np]
            nb2_c = np.where((v128_c >= 0.50) & (hp0_c < 0.90) & ((nb2_c != 0) | is_b_np), 1, 0).astype(np.int32)
            # Re-activate alive for blurry queries needing blur2 (in case fast-reject killed them)
            alive_c = np.where(nb2_c != 0, 1, alive_c).astype(np.int32)

            alive_out[s0:s1] = alive_c
            H_cur_out[s0:s1] = d_H.cpu().numpy().reshape(ck, 3, 3)
            H_init_out[s0:s1] = d_H_init.cpu().numpy().reshape(ck, 3, 3)
            # Only D2H w144 for alive rows!
            if int(alive_c.sum()) > 0:
                w_out[s0:s1] = d_w144.cpu().numpy()
            v128_out[s0:s1] = v128_c
            hp0_out[s0:s1] = hp0_c
            zncc0_out[s0:s1] = d_zncc.cpu().numpy()
            need_b2_out[s0:s1] = nb2_c

    # 4) Run ALL blur2 2nd-ECC candidates ON GPU right here while d_out_rgbs is still resident!
    b2_jobs_k: list[int] = []
    b2_rois: list[int] = []
    b2_qis: list[int] = []
    b2_sigs: list[float] = []
    b2_Hs: list[np.ndarray] = []
    for k_i in range(n_k):
        if need_b2_out[k_i] == 0:
            continue
        qi = int(k_qi[k_i])
        is_b = bool(qbank.is_blurry_np[qi])
        sig = 1.5 if is_b else 1.2
        b2_jobs_k.append(k_i)
        b2_rois.append(int(k_roi_id[k_i]))
        b2_qis.append(qi)
        b2_sigs.append(sig)
        b2_Hs.append(H_cur_out[k_i].reshape(9))
        if is_b and float(hp0_out[k_i]) < 0.50:
            b2_jobs_k.append(k_i)
            b2_rois.append(int(k_roi_id[k_i]))
            b2_qis.append(qi)
            b2_sigs.append(sig)
            b2_Hs.append(H_init_out[k_i].reshape(9))

    b2_results: dict[int, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    b2_best_hp = hp0_out.copy()
    b2_best_zncc = zncc0_out.copy()
    orig_v128 = v128_out.copy()
    orig_best_psf = metrics_out[:, 3].copy() if metrics_out is not None else None
    if b2_jobs_k:
        n_b2 = len(b2_jobs_k)
        b2_roi_np = np.asarray(b2_rois, dtype=np.int32)
        b2_qi_np = np.asarray(b2_qis, dtype=np.int32)
        b2_sig_np = np.asarray(b2_sigs, dtype=np.float32)
        b2_H_np = np.stack(b2_Hs, axis=0).astype(np.float64)

        for b0 in range(0, n_b2, chunk_k):
            b1 = min(n_b2, b0 + chunk_k)
            cb = b1 - b0
            d_br = torch.from_numpy(b2_roi_np[b0:b1]).to(dev, non_blocking=True)
            d_bq = torch.from_numpy(b2_qi_np[b0:b1]).to(dev, non_blocking=True)
            d_bs = torch.from_numpy(b2_sig_np[b0:b1]).to(dev, non_blocking=True)
            d_bH = torch.from_numpy(b2_H_np[b0:b1]).to(dev, non_blocking=True)
            d_bws = torch.empty((cb, 128000), device=dev, dtype=torch.float32)
            d_bw = torch.empty((cb, 144, 144, 3), device=dev, dtype=torch.uint8)
            d_bv = torch.empty((cb,), device=dev, dtype=torch.float32)
            d_bok = torch.empty((cb,), device=dev, dtype=torch.int32)
            d_bhp2 = torch.empty((cb,), device=dev, dtype=torch.float32)
            d_bzn2 = torch.empty((cb,), device=dev, dtype=torch.float32)

            launch_kernel(
                kernels["k_ecc_blur2_batch"],
                (cb, 1, 1),
                (256, 1, 1),
                (
                    ctypes.c_void_p(d_out_rgbs.data_ptr()),
                    ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
                    ctypes.c_void_p(d_roi_rw.data_ptr()),
                    ctypes.c_void_p(d_roi_rh.data_ptr()),
                    ctypes.c_void_p(d_br.data_ptr()),
                    ctypes.c_void_p(d_bq.data_ptr()),
                    ctypes.c_void_p(d_bs.data_ptr()),
                    ctypes.c_void_p(qbank.d_qg.data_ptr()),
                    ctypes.c_void_p(qbank.d_qhp.data_ptr()),
                    ctypes.c_void_p(qbank.d_Tu0.data_ptr()),
                    ctypes.c_void_p(qbank.d_HJ0.data_ptr()),
                    ctypes.c_void_p(qbank.d_ok0.data_ptr()),
                    ctypes.c_int(int(ecc_mode)),
                    ctypes.c_void_p(d_bH.data_ptr()),
                    ctypes.c_void_p(d_bws.data_ptr()),
                    ctypes.c_void_p(d_bw.data_ptr()),
                    ctypes.c_void_p(d_bv.data_ptr()),
                    ctypes.c_void_p(d_bok.data_ptr()),
                    ctypes.c_void_p(d_bhp2.data_ptr()),
                    ctypes.c_void_p(d_bzn2.data_ptr()),
                ),
                dev,
            )
            if score_on_gpu:
                d_bscore_act = ((d_bok != 0) & ((d_bhp2 >= 0.14) | (d_bzn2 >= 0.38))).to(torch.int32)
                d_bm = torch.zeros((cb, 10), device=dev, dtype=torch.float32)
                d_bm[:, 8] = 999.0
                launch_kernel(
                    kernels["k_score_warped_patch_batch"],
                    (cb, 1, 1),
                    (256, 1, 1),
                    (
                        ctypes.c_void_p(d_bw.data_ptr()),
                        ctypes.c_void_p(d_bv.data_ptr()),
                        ctypes.c_void_p(d_bq.data_ptr()),
                        ctypes.c_void_p(d_bscore_act.data_ptr()),
                        ctypes.c_void_p(qbank.d_qg.data_ptr()),
                        ctypes.c_void_p(qbank.d_qhp.data_ptr()),
                        ctypes.c_void_p(qbank.d_qrgb_hp.data_ptr()),
                        ctypes.c_void_p(qbank.d_qrgb_u8.data_ptr()),
                        ctypes.c_void_p(qbank.d_qlab_u8.data_ptr()),
                        ctypes.c_void_p(d_bws.data_ptr()),
                        ctypes.c_void_p(d_bm.data_ptr()),
                    ),
                    dev,
                )
                del d_bws
                bok_np = d_bok.cpu().numpy()
                bhp2_np = d_bhp2.cpu().numpy()
                bzn2_np = d_bzn2.cpu().numpy()
                bm_np = d_bm.cpu().numpy()
                bv_np = d_bv.cpu().numpy()
                bH_np = d_bH.cpu().numpy().reshape(cb, 3, 3)
                assert metrics_out is not None and orig_best_psf is not None
                win_lis: list[int] = []
                win_kis: list[int] = []
                for li in range(cb):
                    if not bok_np[li]:
                        continue
                    ki_orig = b2_jobs_k[b0 + li]
                    hp2_v = float(bhp2_np[li])
                    zn2_v = float(bzn2_np[li])
                    if hp2_v > float(b2_best_hp[ki_orig]):
                        b2_best_hp[ki_orig] = hp2_v
                    if zn2_v > float(b2_best_zncc[ki_orig]):
                        b2_best_zncc[ki_orig] = zn2_v
                    if (
                        (hp2_v >= float(hp0_out[ki_orig]) - 0.03)
                        and (hp2_v >= 0.14 or zn2_v >= 0.38)
                        and float(orig_v128[ki_orig]) >= 0.50
                        and float(orig_best_psf[ki_orig]) < 0.90
                        and float(bm_np[li, 3]) > float(metrics_out[ki_orig, 3]) + 1e-4
                    ):
                        metrics_out[ki_orig] = bm_np[li]
                        H_cur_out[ki_orig] = bH_np[li]
                        v128_out[ki_orig] = float(bv_np[li])
                        win_lis.append(li)
                        win_kis.append(ki_orig)
                if win_lis:
                    d_widx = torch.from_numpy(np.asarray(win_lis, dtype=np.int64)).to(dev, non_blocking=True)
                    bw_sub = d_bw.index_select(0, d_widx)[:, 8:136, 8:136, :].contiguous().cpu().numpy()
                    for idx_wi, ki_orig in enumerate(win_kis):
                        w_out[ki_orig] = bw_sub[idx_wi]
            else:
                del d_bws
                bok_np = d_bok.cpu().numpy()
                bhp2_np = d_bhp2.cpu().numpy()
                bzn2_np = d_bzn2.cpu().numpy()
                # Filter in VRAM: only D2H & score candidates that actually improved over hp0 or are viable!
                keep_mask = np.zeros((cb,), dtype=bool)
                for li in range(cb):
                    if not bok_np[li]:
                        continue
                    ki_orig = b2_jobs_k[b0 + li]
                    hp2_v = float(bhp2_np[li])
                    zn2_v = float(bzn2_np[li])
                    if hp2_v > float(b2_best_hp[ki_orig]):
                        b2_best_hp[ki_orig] = hp2_v
                    if zn2_v > float(b2_best_zncc[ki_orig]):
                        b2_best_zncc[ki_orig] = zn2_v
                    if (hp2_v >= float(hp0_out[ki_orig]) - 0.03) and (hp2_v >= 0.14 or zn2_v >= 0.38):
                        keep_mask[li] = True
                if keep_mask.any():
                    bH_out = d_bH.cpu().numpy().reshape(cb, 3, 3)
                    bw_out = d_bw.cpu().numpy()
                    bv_out = d_bv.cpu().numpy()
                    for li in range(cb):
                        if keep_mask[li]:
                            ki_orig = b2_jobs_k[b0 + li]
                            b2_results.setdefault(ki_orig, []).append((bH_out[li], bw_out[li], float(bv_out[li])))

        # After blur2, drop dead rejects that STILL have hp < 0.14 and zncc < 0.38!
        for k_i in range(n_k):
            if need_b2_out[k_i] and float(b2_best_hp[k_i]) < 0.14 and float(b2_best_zncc[k_i]) < 0.38:
                alive_out[k_i] = 0
                b2_results.pop(k_i, None)

    return alive_out, H_cur_out, w_out, v128_out, b2_results, metrics_out
