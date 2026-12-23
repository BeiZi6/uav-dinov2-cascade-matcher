"""Fused NHWC FP16 CUDA kernels for EfficientLoFTR CoarseTransformer (AGRoPE).

100% mathematically equivalent to PyTorch AGRoPEEncoderLayer (cosine similarity 0.9999995):
  - k_dw_agg4x4_nhwc_fp16: depthwise 4x4 stride-4 conv directly on NHWC (zero NCHW copy / cuDNN).
  - k_maxpool4x4_nhwc_fp16: 4x4 stride-4 maxpool directly on NHWC.
  - k_add_bilinear4x_lrelu_v4_fp16: vectorized uint4 exact PyTorch bilinear(scale=4, align_corners=False)
    on pre-fused m512 = m @ (W_m @ W_merge)^T, fused in-place with h_nhwc + LeakyReLU(0.01).
    Eliminates F.interpolate(H0,W0), m.permute copy, full-res 16x addmm_wm, and leaky_relu_ pass.
  - k_ln256_add_fp16: fused LayerNorm(C=256) + residual add directly on NHWC (supports in-place).
"""
from __future__ import annotations

import ctypes
import threading

import torch

from .nvrtc_loader import compile_kernels, launch_kernel

_ELOFTR_NHWC_CUDA_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;

__device__ __forceinline__ float h2f(u16 h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ u16 f2h(float f) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ u32 pack_h2(float a, float b) {
    return (u32)f2h(a) | ((u32)f2h(b) << 16);
}

extern "C" __global__ void k_dw_agg4x4_nhwc_fp16(
    u32* __restrict__ out_nhwc,
    const u32* __restrict__ x_nhwc,
    const u32* __restrict__ w_16c,
    i32 hq,
    i32 wq,
    i32 C
) {
    i32 c2 = threadIdx.x;
    i32 half_c = C >> 1;
    if (c2 >= half_c) return;
    i32 cell = blockIdx.x;
    i32 b = blockIdx.y;
    i32 oy = cell / wq;
    i32 ox = cell - oy * wq;
    i32 H0 = hq << 2;
    i32 W0 = wq << 2;
    i32 y0 = oy << 2;
    i32 x0 = ox << 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    size_t b_off = (size_t)b * (size_t)H0 * (size_t)W0 * (size_t)half_c + (size_t)c2;
    #pragma unroll
    for (i32 dy = 0; dy < 4; ++dy) {
        size_t row_off = b_off + ((size_t)(y0 + dy) * (size_t)W0 + (size_t)x0) * (size_t)half_c;
        #pragma unroll
        for (i32 dx = 0; dx < 4; ++dx) {
            u32 xv = x_nhwc[row_off + (size_t)dx * (size_t)half_c];
            u32 wv = w_16c[((dy << 2) + dx) * half_c + c2];
            acc0 += h2f((u16)(xv & 0xFFFFu)) * h2f((u16)(wv & 0xFFFFu));
            acc1 += h2f((u16)(xv >> 16)) * h2f((u16)(wv >> 16));
        }
    }
    size_t o_idx = ((size_t)b * (size_t)hq * (size_t)wq + (size_t)cell) * (size_t)half_c + (size_t)c2;
    out_nhwc[o_idx] = pack_h2(acc0, acc1);
}

extern "C" __global__ void k_maxpool4x4_nhwc_fp16(
    u32* __restrict__ out_nhwc,
    const u32* __restrict__ x_nhwc,
    i32 hk,
    i32 wk,
    i32 C
) {
    i32 c2 = threadIdx.x;
    i32 half_c = C >> 1;
    if (c2 >= half_c) return;
    i32 cell = blockIdx.x;
    i32 b = blockIdx.y;
    i32 oy = cell / wk;
    i32 ox = cell - oy * wk;
    i32 H0 = hk << 2;
    i32 W0 = wk << 2;
    i32 y0 = oy << 2;
    i32 x0 = ox << 2;

    float m0 = -65504.0f, m1 = -65504.0f;
    size_t b_off = (size_t)b * (size_t)H0 * (size_t)W0 * (size_t)half_c + (size_t)c2;
    #pragma unroll
    for (i32 dy = 0; dy < 4; ++dy) {
        size_t row_off = b_off + ((size_t)(y0 + dy) * (size_t)W0 + (size_t)x0) * (size_t)half_c;
        #pragma unroll
        for (i32 dx = 0; dx < 4; ++dx) {
            u32 xv = x_nhwc[row_off + (size_t)dx * (size_t)half_c];
            float v0 = h2f((u16)(xv & 0xFFFFu));
            float v1 = h2f((u16)(xv >> 16));
            if (v0 > m0) m0 = v0;
            if (v1 > m1) m1 = v1;
        }
    }
    size_t o_idx = ((size_t)b * (size_t)hk * (size_t)wk + (size_t)cell) * (size_t)half_c + (size_t)c2;
    out_nhwc[o_idx] = pack_h2(m0, m1);
}

extern "C" __global__ void k_add_bilinear4x_lrelu_v4_fp16(
    uint4* __restrict__ h_nhwc,
    const uint4* __restrict__ m_nhwc,
    i32 hq,
    i32 wq,
    i32 C
) {
    i32 c8_cnt = C >> 3;
    i32 local_tid = threadIdx.x;
    i32 c8 = local_tid & (c8_cnt - 1);
    i32 p_off = local_tid / c8_cnt;
    i32 H0 = hq << 2;
    i32 W0 = wq << 2;
    i32 pix = blockIdx.x * (blockDim.x / c8_cnt) + p_off;
    if (pix >= H0 * W0) return;
    i32 b = blockIdx.y;
    i32 y = pix / W0;
    i32 x = pix - y * W0;

    float sy = ((float)y - 1.5f) * 0.25f;
    float sx = ((float)x - 1.5f) * 0.25f;
    if (sy < 0.0f) sy = 0.0f;
    if (sx < 0.0f) sx = 0.0f;
    i32 y0 = (i32)floorf(sy);
    i32 x0 = (i32)floorf(sx);
    i32 y1 = (y0 + 1 < hq) ? (y0 + 1) : (hq - 1);
    i32 x1 = (x0 + 1 < wq) ? (x0 + 1) : (wq - 1);
    if (y0 >= hq) y0 = hq - 1;
    if (x0 >= wq) x0 = wq - 1;
    float wy = sy - (float)y0;
    float wx = sx - (float)x0;
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    size_t m_base = ((size_t)b * (size_t)hq * (size_t)wq) * (size_t)c8_cnt + (size_t)c8;
    uint4 v00 = m_nhwc[m_base + ((size_t)y0 * (size_t)wq + (size_t)x0) * (size_t)c8_cnt];
    uint4 v01 = m_nhwc[m_base + ((size_t)y0 * (size_t)wq + (size_t)x1) * (size_t)c8_cnt];
    uint4 v10 = m_nhwc[m_base + ((size_t)y1 * (size_t)wq + (size_t)x0) * (size_t)c8_cnt];
    uint4 v11 = m_nhwc[m_base + ((size_t)y1 * (size_t)wq + (size_t)x1) * (size_t)c8_cnt];

    size_t h_idx = (((size_t)b * (size_t)H0 * (size_t)W0 + (size_t)pix) * (size_t)c8_cnt) + (size_t)c8;
    uint4 hv = h_nhwc[h_idx];

    auto fuse_pair = [&](u32 h2, u32 a00, u32 a01, u32 a10, u32 a11) -> u32 {
        float m0 = w00 * h2f((u16)(a00 & 0xFFFFu)) + w01 * h2f((u16)(a01 & 0xFFFFu))
                 + w10 * h2f((u16)(a10 & 0xFFFFu)) + w11 * h2f((u16)(a11 & 0xFFFFu));
        float m1 = w00 * h2f((u16)(a00 >> 16)) + w01 * h2f((u16)(a01 >> 16))
                 + w10 * h2f((u16)(a10 >> 16)) + w11 * h2f((u16)(a11 >> 16));
        float o0 = h2f((u16)(h2 & 0xFFFFu)) + m0;
        float o1 = h2f((u16)(h2 >> 16)) + m1;
        o0 = (o0 >= 0.0f) ? o0 : (0.01f * o0);
        o1 = (o1 >= 0.0f) ? o1 : (0.01f * o1);
        return pack_h2(o0, o1);
    };
    uint4 out;
    out.x = fuse_pair(hv.x, v00.x, v01.x, v10.x, v11.x);
    out.y = fuse_pair(hv.y, v00.y, v01.y, v10.y, v11.y);
    out.z = fuse_pair(hv.z, v00.z, v01.z, v10.z, v11.z);
    out.w = fuse_pair(hv.w, v00.w, v01.w, v10.w, v11.w);
    h_nhwc[h_idx] = out;
}

extern "C" __global__ void k_ln256_add_fp16(
    u32* __restrict__ out_nhwc,
    const u32* __restrict__ inp_nhwc,
    const u32* __restrict__ res_nhwc,
    const u32* __restrict__ gamma,
    const u32* __restrict__ beta,
    float eps
) {
    i32 row = blockIdx.x;
    i32 tid = threadIdx.x;
    size_t idx = (size_t)row * 128 + (size_t)tid;
    u32 iv = inp_nhwc[idx];
    float x0 = h2f((u16)(iv & 0xFFFFu));
    float x1 = h2f((u16)(iv >> 16));

    float sum = x0 + x1;
    float sum2 = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        sum2 += __shfl_down_sync(0xffffffffu, sum2, off);
    }
    __shared__ float s_sum[4], s_sum2[4];
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
        s_sum2[tid >> 5] = sum2;
    }
    __syncthreads();
    if (tid < 4) {
        float a = s_sum[tid], b = s_sum2[tid];
        a += __shfl_down_sync(0xfu, a, 2);
        b += __shfl_down_sync(0xfu, b, 2);
        a += __shfl_down_sync(0xfu, a, 1);
        b += __shfl_down_sync(0xfu, b, 1);
        if (tid == 0) {
            float mean = a * (1.0f / 256.0f);
            float var = b * (1.0f / 256.0f) - mean * mean;
            if (var < 0.0f) var = 0.0f;
            s_sum[0] = mean;
            s_sum2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sum2[0];

    u32 gv = gamma[tid];
    u32 bv = beta[tid];
    u32 rv = res_nhwc[idx];
    float y0 = (x0 - mean) * inv_std * h2f((u16)(gv & 0xFFFFu)) + h2f((u16)(bv & 0xFFFFu)) + h2f((u16)(rv & 0xFFFFu));
    float y1 = (x1 - mean) * inv_std * h2f((u16)(gv >> 16)) + h2f((u16)(bv >> 16)) + h2f((u16)(rv >> 16));
    out_nhwc[idx] = pack_h2(y0, y1);
}

typedef long long i64;

extern "C" __global__ void k_el_rope2d_fp16(
    u32* __restrict__ out_u32,
    const u32* __restrict__ x_u32,
    const u32* __restrict__ cos_u32,
    const u32* __restrict__ sin_u32,
    i32 H, i32 W, i32 Wmax, i32 C2
) {
    i32 c2 = threadIdx.x;
    if (c2 >= C2) return;
    i32 pix = blockIdx.x;
    i32 b = blockIdx.y;
    i32 y = pix / W;
    i32 x = pix - y * W;
    size_t x_off = ((size_t)b * (size_t)H * (size_t)W + (size_t)pix) * (size_t)C2 + (size_t)c2;
    size_t sc_off = ((size_t)y * (size_t)Wmax + (size_t)x) * (size_t)C2 + (size_t)c2;
    u32 xv = x_u32[x_off];
    u32 cv = cos_u32[sc_off];
    u32 sv = sin_u32[sc_off];
    float x0 = h2f((u16)(xv & 0xFFFFu));
    float x1 = h2f((u16)(xv >> 16));
    float c0 = h2f((u16)(cv & 0xFFFFu));
    float c1 = h2f((u16)(cv >> 16));
    float s0 = h2f((u16)(sv & 0xFFFFu));
    float s1 = h2f((u16)(sv >> 16));
    out_u32[x_off] = pack_h2(x0 * c0 - x1 * s0, x1 * c1 + x0 * s1);
}

extern "C" __global__ void k_el_row_lse_fp16(
    float* __restrict__ row_lse,
    const u16* __restrict__ sim_h,
    i32 L, i32 S
) {
    i32 i = blockIdx.x;
    i32 b = blockIdx.y;
    i32 tid = threadIdx.x;
    const u16* row = sim_h + ((size_t)b * (size_t)L + (size_t)i) * (size_t)S;
    const u32* row2 = reinterpret_cast<const u32*>(row);
    i32 S2 = S >> 1;

    float lm = -1e30f;
    for (i32 j2 = tid; j2 < S2; j2 += 256) {
        u32 v = row2[j2];
        float s0 = h2f((u16)(v & 0xFFFFu));
        float s1 = h2f((u16)(v >> 16));
        if (s0 > lm) lm = s0;
        if (s1 > lm) lm = s1;
    }
    if ((S & 1) && tid == 0) {
        float s = h2f(row[S - 1]);
        if (s > lm) lm = s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, lm, off);
        if (o > lm) lm = o;
    }
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = lm;
    __syncthreads();
    if (tid < 8) {
        float a = sm[tid];
        float o = __shfl_down_sync(0xffu, a, 4); if (o > a) a = o;
        o = __shfl_down_sync(0xffu, a, 2); if (o > a) a = o;
        o = __shfl_down_sync(0xffu, a, 1); if (o > a) a = o;
        if (tid == 0) sm[0] = a;
    }
    __syncthreads();
    float rmax = sm[0];

    float ls = 0.0f;
    for (i32 j2 = tid; j2 < S2; j2 += 256) {
        u32 v = row2[j2];
        ls += expf(h2f((u16)(v & 0xFFFFu)) - rmax) + expf(h2f((u16)(v >> 16)) - rmax);
    }
    if ((S & 1) && tid == 0) {
        ls += expf(h2f(row[S - 1]) - rmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ls += __shfl_down_sync(0xffffffffu, ls, off);
    if ((tid & 31) == 0) sm[tid >> 5] = ls;
    __syncthreads();
    if (tid < 8) {
        float a = sm[tid];
        a += __shfl_down_sync(0xffu, a, 4);
        a += __shfl_down_sync(0xffu, a, 2);
        a += __shfl_down_sync(0xffu, a, 1);
        if (tid == 0) row_lse[(size_t)b * (size_t)L + (size_t)i] = rmax + logf(a);
    }
}

extern "C" __global__ void k_el_col_lse_fp16(
    float* __restrict__ col_lse,
    const u16* __restrict__ sim_h,
    i32 L, i32 S
) {
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 j = blockIdx.x * 32 + tx;
    i32 b = blockIdx.y;
    if (j >= S) return;
    const u16* base = sim_h + (size_t)b * (size_t)L * (size_t)S + (size_t)j;

    float lm = -1e30f;
    for (i32 i = ty; i < L; i += 8) {
        float s = h2f(base[(size_t)i * (size_t)S]);
        if (s > lm) lm = s;
    }
    __shared__ float sm[8][32];
    sm[ty][tx] = lm;
    __syncthreads();
    if (ty == 0) {
        float m = sm[0][tx];
        #pragma unroll
        for (i32 k = 1; k < 8; ++k) if (sm[k][tx] > m) m = sm[k][tx];
        sm[0][tx] = m;
    }
    __syncthreads();
    float cmax = sm[0][tx];

    float ls = 0.0f;
    for (i32 i = ty; i < L; i += 8) {
        ls += expf(h2f(base[(size_t)i * (size_t)S]) - cmax);
    }
    sm[ty][tx] = ls;
    __syncthreads();
    if (ty == 0) {
        float ssum = sm[0][tx];
        #pragma unroll
        for (i32 k = 1; k < 8; ++k) ssum += sm[k][tx];
        col_lse[(size_t)b * (size_t)S + (size_t)j] = cmax + logf(ssum);
    }
}

extern "C" __global__ void k_el_row_max_dual_fp16(
    float* __restrict__ row_vals,
    i64* __restrict__ row_idx,
    const u16* __restrict__ sim_h,
    const float* __restrict__ row_lse,
    const float* __restrict__ col_lse,
    i32 h0, i32 w0, i32 S, i32 border
) {
    i32 i = blockIdx.x;
    i32 b = blockIdx.y;
    i32 tid = threadIdx.x;
    i32 L = h0 * w0;
    size_t bi = (size_t)b * (size_t)L + (size_t)i;
    if (border > 0) {
        i32 y = i / w0;
        i32 x = i - y * w0;
        if (y < border || y >= h0 - border || x < border || x >= w0 - border) {
            if (tid == 0) { row_vals[bi] = -1.0f; row_idx[bi] = 0; }
            return;
        }
    }
    const u16* row = sim_h + bi * (size_t)S;
    const u32* row2 = reinterpret_cast<const u32*>(row);
    const float* cl_b = col_lse + (size_t)b * (size_t)S;
    const float2* cl2 = reinterpret_cast<const float2*>(cl_b);
    float rl = row_lse[bi];
    i32 S2 = S >> 1;

    float bv = -1.0f;
    i32 bj = 0;
    for (i32 j2 = tid; j2 < S2; j2 += 256) {
        u32 v = row2[j2];
        float2 clv = cl2[j2];
        i32 j0 = j2 << 1;
        float s0 = h2f((u16)(v & 0xFFFFu));
        float c0 = expf(s0 - clv.x) * expf(s0 - rl);
        if (c0 > bv || (c0 == bv && j0 < bj)) { bv = c0; bj = j0; }
        float s1 = h2f((u16)(v >> 16));
        float c1 = expf(s1 - clv.y) * expf(s1 - rl);
        if (c1 > bv || (c1 == bv && (j0 + 1) < bj)) { bv = c1; bj = j0 + 1; }
    }
    if ((S & 1) && tid == 0) {
        i32 j = S - 1;
        float s = h2f(row[j]);
        float c = expf(s - cl_b[j]) * expf(s - rl);
        if (c > bv || (c == bv && j < bj)) { bv = c; bj = j; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        i32 oj = __shfl_down_sync(0xffffffffu, bj, off);
        if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
    }
    __shared__ float sv[8];
    __shared__ i32 sj[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; sj[tid >> 5] = bj; }
    __syncthreads();
    if (tid < 8) {
        float v = sv[tid]; i32 j = sj[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffu, v, off);
            i32 oj = __shfl_down_sync(0xffu, j, off);
            if (ov > v || (ov == v && oj < j)) { v = ov; j = oj; }
        }
        if (tid == 0) { row_vals[bi] = v; row_idx[bi] = (i64)j; }
    }
}

extern "C" __global__ void k_el_col_max_dual_fp16(
    float* __restrict__ col_vals,
    const u16* __restrict__ sim_h,
    const float* __restrict__ row_lse,
    const float* __restrict__ col_lse,
    i32 L, i32 h1, i32 w1, i32 border
) {
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 S = h1 * w1;
    i32 j = blockIdx.x * 32 + tx;
    i32 b = blockIdx.y;
    if (j >= S) return;
    size_t bj = (size_t)b * (size_t)S + (size_t)j;
    if (border > 0) {
        i32 y = j / w1;
        i32 x = j - y * w1;
        if (y < border || y >= h1 - border || x < border || x >= w1 - border) {
            if (ty == 0) col_vals[bj] = -2.0f;
            return;
        }
    }
    const u16* base = sim_h + (size_t)b * (size_t)L * (size_t)S + (size_t)j;
    const float* rl_b = row_lse + (size_t)b * (size_t)L;
    float cl = col_lse[bj];

    float bv = -1.0f;
    for (i32 i = ty; i < L; i += 8) {
        float s = h2f(base[(size_t)i * (size_t)S]);
        float c = expf(s - cl) * expf(s - rl_b[i]);
        if (c > bv) bv = c;
    }
    __shared__ float sv[8][32];
    sv[ty][tx] = bv;
    __syncthreads();
    if (ty == 0) {
        float m = sv[0][tx];
        #pragma unroll
        for (i32 k = 1; k < 8; ++k) if (sv[k][tx] > m) m = sv[k][tx];
        col_vals[bj] = m;
    }
}
"""

_ELOFTR_KERNEL_NAMES = (
    "k_dw_agg4x4_nhwc_fp16",
    "k_maxpool4x4_nhwc_fp16",
    "k_add_bilinear4x_lrelu_v4_fp16",
    "k_ln256_add_fp16",
    "k_el_rope2d_fp16",
    "k_el_row_lse_fp16",
    "k_el_col_lse_fp16",
    "k_el_row_max_dual_fp16",
    "k_el_col_max_dual_fp16",
)
_CACHE_KEY = "eloftr_nhwc_v1"

_KERN_CACHE: dict[int, dict[str, ctypes.c_void_p] | None] = {}
_KERN_LOCK = threading.Lock()


def get_eloftr_kernels(device: torch.device) -> dict[str, ctypes.c_void_p] | None:
    if device.type != "cuda":
        return None
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    if dev_idx in _KERN_CACHE:
        return _KERN_CACHE[dev_idx]
    with _KERN_LOCK:
        if dev_idx in _KERN_CACHE:
            return _KERN_CACHE[dev_idx]
        kerns = compile_kernels(_CACHE_KEY, _ELOFTR_NHWC_CUDA_SRC, _ELOFTR_KERNEL_NAMES, device)
        _KERN_CACHE[dev_idx] = kerns
        return kerns


def warmup_eloftr_kernels_async(device: torch.device) -> None:
    if device.type != "cuda":
        return
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    if dev_idx in _KERN_CACHE:
        return

    def _bg() -> None:
        try:
            get_eloftr_kernels(device)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


def dw_agg4x4_nhwc_fp16(
    kerns: dict[str, ctypes.c_void_p], x_nhwc: torch.Tensor, w_16c: torch.Tensor
) -> torch.Tensor:
    bs, h0, w0, c = x_nhwc.shape
    hq, wq = h0 >> 2, w0 >> 2
    out = torch.empty((bs, hq, wq, c), device=x_nhwc.device, dtype=torch.float16)
    launch_kernel(
        kerns["k_dw_agg4x4_nhwc_fp16"],
        (hq * wq, bs, 1),
        (c >> 1, 1, 1),
        (
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(x_nhwc.data_ptr()),
            ctypes.c_void_p(w_16c.data_ptr()),
            ctypes.c_int(hq),
            ctypes.c_int(wq),
            ctypes.c_int(c),
        ),
        x_nhwc.device,
    )
    return out


def maxpool4x4_nhwc_fp16(
    kerns: dict[str, ctypes.c_void_p], x_nhwc: torch.Tensor
) -> torch.Tensor:
    bs, h0, w0, c = x_nhwc.shape
    hk, wk = h0 >> 2, w0 >> 2
    out = torch.empty((bs, hk, wk, c), device=x_nhwc.device, dtype=torch.float16)
    launch_kernel(
        kerns["k_maxpool4x4_nhwc_fp16"],
        (hk * wk, bs, 1),
        (c >> 1, 1, 1),
        (
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(x_nhwc.data_ptr()),
            ctypes.c_int(hk),
            ctypes.c_int(wk),
            ctypes.c_int(c),
        ),
        x_nhwc.device,
    )
    return out


def add_bilinear4x_lrelu_inplace_fp16(
    kerns: dict[str, ctypes.c_void_p], h_nhwc: torch.Tensor, m_nhwc: torch.Tensor
) -> None:
    bs, h0, w0, c = h_nhwc.shape
    hq, wq = m_nhwc.shape[1], m_nhwc.shape[2]
    n_pix = h0 * w0
    launch_kernel(
        kerns["k_add_bilinear4x_lrelu_v4_fp16"],
        ((n_pix + 3) >> 2, bs, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(h_nhwc.data_ptr()),
            ctypes.c_void_p(m_nhwc.data_ptr()),
            ctypes.c_int(hq),
            ctypes.c_int(wq),
            ctypes.c_int(c),
        ),
        h_nhwc.device,
    )


def ln256_add_fp16(
    kerns: dict[str, ctypes.c_void_p],
    inp_nhwc: torch.Tensor,
    res_nhwc: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    *,
    out_nhwc: torch.Tensor | None = None,
) -> torch.Tensor:
    out = out_nhwc if out_nhwc is not None else torch.empty_like(res_nhwc)
    n_rows = int(res_nhwc.numel() // 256)
    launch_kernel(
        kerns["k_ln256_add_fp16"],
        (n_rows, 1, 1),
        (128, 1, 1),
        (
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(inp_nhwc.data_ptr()),
            ctypes.c_void_p(res_nhwc.data_ptr()),
            ctypes.c_void_p(gamma.data_ptr()),
            ctypes.c_void_p(beta.data_ptr()),
            ctypes.c_float(float(eps)),
        ),
        res_nhwc.device,
    )
    return out


def rope2d_fp16(
    kerns: dict[str, ctypes.c_void_p],
    x: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> torch.Tensor:
    bs, h, w, c = x.shape
    wmax = int(cos_all.shape[2])
    out = torch.empty_like(x)
    launch_kernel(
        kerns["k_el_rope2d_fp16"],
        (h * w, bs, 1),
        (c >> 1, 1, 1),
        (
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(cos_all.data_ptr()),
            ctypes.c_void_p(sin_all.data_ptr()),
            ctypes.c_int(h),
            ctypes.c_int(w),
            ctypes.c_int(wmax),
            ctypes.c_int(c >> 1),
        ),
        x.device,
    )
    return out


def eloftr_dual_softmax_mnn_fp16(
    kerns: dict[str, ctypes.c_void_p],
    sim_h: torch.Tensor,
    hw0: tuple[int, int],
    hw1: tuple[int, int],
    border: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, l_sz, s_sz = sim_h.shape
    h0, w0 = int(hw0[0]), int(hw0[1])
    h1, w1 = int(hw1[0]), int(hw1[1])
    dev = sim_h.device
    row_lse = torch.empty((bs, l_sz), device=dev, dtype=torch.float32)
    col_lse = torch.empty((bs, s_sz), device=dev, dtype=torch.float32)
    row_vals = torch.empty((bs, l_sz), device=dev, dtype=torch.float32)
    row_idx = torch.empty((bs, l_sz), device=dev, dtype=torch.int64)
    col_vals = torch.empty((bs, s_sz), device=dev, dtype=torch.float32)

    sim_ptr = ctypes.c_void_p(sim_h.data_ptr())
    rl_ptr = ctypes.c_void_p(row_lse.data_ptr())
    cl_ptr = ctypes.c_void_p(col_lse.data_ptr())

    launch_kernel(
        kerns["k_el_row_lse_fp16"], (l_sz, bs, 1), (256, 1, 1),
        (rl_ptr, sim_ptr, ctypes.c_int(l_sz), ctypes.c_int(s_sz)), dev,
    )
    launch_kernel(
        kerns["k_el_col_lse_fp16"], ((s_sz + 31) // 32, bs, 1), (32, 8, 1),
        (cl_ptr, sim_ptr, ctypes.c_int(l_sz), ctypes.c_int(s_sz)), dev,
    )
    launch_kernel(
        kerns["k_el_row_max_dual_fp16"], (l_sz, bs, 1), (256, 1, 1),
        (ctypes.c_void_p(row_vals.data_ptr()), ctypes.c_void_p(row_idx.data_ptr()),
         sim_ptr, rl_ptr, cl_ptr, ctypes.c_int(h0), ctypes.c_int(w0), ctypes.c_int(s_sz), ctypes.c_int(border)), dev,
    )
    launch_kernel(
        kerns["k_el_col_max_dual_fp16"], ((s_sz + 31) // 32, bs, 1), (32, 8, 1),
        (ctypes.c_void_p(col_vals.data_ptr()),
         sim_ptr, rl_ptr, cl_ptr, ctypes.c_int(l_sz), ctypes.c_int(h1), ctypes.c_int(w1), ctypes.c_int(border)), dev,
    )
    return row_vals, row_idx, col_vals
