"""Fused pure-PyTorch/CUDA native kernels for LightGlue, SuperPoint NMS, and DINOv2.

All kernels are exact FP32-accumulated algebraic equivalents of the PyTorch ops they replace:
  - k_lg_rope_qk_fp16: fused QKV split + RoPE on (Q, K) -> contiguous (B, H, N, D) FP16.
  - k_lg_ln512_gelu_fp16: fused in-place LayerNorm(512) + exact erf GELU in FP32.
  - k_lg_row_lse_fp16 / k_lg_col_lse_fp16 / k_lg_row_max_fp16 / k_lg_col_max_fp16:
    zero-allocation fused dual-log-softmax + matchability + MNN argmax for LightGlue.
  - k_sp_nms_r4_pass1_fp32 / k_sp_nms_r4_iter_fp32:
    bit-exact 2-iteration 9x9 greedy NMS + border masking in shared memory for SuperPoint.
  - k_dino_add_ln_fp16:
    fused residual add + LayerNorm(768/1024) in one vectorized pass for DINOv2 ViT blocks.
"""
from __future__ import annotations

import ctypes
import threading

import torch

from .nvrtc_loader import compile_kernels, launch_kernel

_LG_SP_CUDA_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef long long i64;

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

// ============================================================================
// 1. LightGlue fused QKV split + RoPE -> contiguous Q, K (B, H, N, D)
//    qkv_u32: (B, N, 3, H, D/2) u32  (for H=4, D=64 -> D/2=32, stride_n = 3*H*32 = 384)
//    enc_u32: (2, B, N, D/2) u32     (enc[0]=cos, enc[1]=sin)
//    Grid: (N, B, 1), Block: (H * (D/2), 1, 1)  [for H=4, D=64 -> 128 threads]
// ============================================================================
extern "C" __global__ void k_lg_rope_qk_fp16(
    u32* __restrict__ q_out,
    u32* __restrict__ k_out,
    const u32* __restrict__ qkv_u32,
    const u32* __restrict__ enc_u32,
    i32 B, i32 N, i32 H, i32 D2
) {
    i32 tid = threadIdx.x;
    i32 h = tid / D2;
    i32 dp = tid - h * D2;
    if (h >= H) return;
    i32 n = blockIdx.x;
    i32 b = blockIdx.y;

    size_t enc_stride = (size_t)B * (size_t)N * (size_t)D2;
    size_t e_off = ((size_t)b * (size_t)N + (size_t)n) * (size_t)D2 + (size_t)dp;
    u32 cv = enc_u32[e_off];
    u32 sv = enc_u32[enc_stride + e_off];
    float c0 = h2f((u16)(cv & 0xFFFFu));
    float c1 = h2f((u16)(cv >> 16));
    float s0 = h2f((u16)(sv & 0xFFFFu));
    float s1 = h2f((u16)(sv >> 16));

    size_t hd2 = (size_t)H * (size_t)D2;
    size_t qkv_base = ((size_t)b * (size_t)N + (size_t)n) * (3 * hd2) + (size_t)h * (size_t)D2 + (size_t)dp;
    u32 qv = qkv_u32[qkv_base];
    u32 kv = qkv_u32[qkv_base + hd2];

    float q0 = h2f((u16)(qv & 0xFFFFu));
    float q1 = h2f((u16)(qv >> 16));
    float k0 = h2f((u16)(kv & 0xFFFFu));
    float k1 = h2f((u16)(kv >> 16));

    size_t o_off = (((size_t)b * (size_t)H + (size_t)h) * (size_t)N + (size_t)n) * (size_t)D2 + (size_t)dp;
    q_out[o_off] = pack_h2(q0 * c0 - q1 * s0, q1 * c1 + q0 * s1);
    k_out[o_off] = pack_h2(k0 * c0 - k1 * s0, k1 * c1 + k0 * s1);
}

// ============================================================================
// 2. LightGlue fused in-place LayerNorm(512) + exact erf GELU (FP16 IO, FP32 math)
//    Grid: (M, 1, 1), Block: (128, 1, 1)  [each thread processes 4 FP16 = 1 uint2]
// ============================================================================
extern "C" __global__ void k_lg_ln512_gelu_fp16(
    uint2* __restrict__ x_u2,
    const uint2* __restrict__ gamma_u2,
    const uint2* __restrict__ beta_u2,
    float eps
) {
    i32 row = blockIdx.x;
    i32 tid = threadIdx.x;
    size_t idx = (size_t)row * 128 + (size_t)tid;
    uint2 xv = x_u2[idx];
    float x0 = h2f((u16)(xv.x & 0xFFFFu));
    float x1 = h2f((u16)(xv.x >> 16));
    float x2 = h2f((u16)(xv.y & 0xFFFFu));
    float x3 = h2f((u16)(xv.y >> 16));

    float sum = x0 + x1 + x2 + x3;
    float sum2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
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
            float mean = a * (1.0f / 512.0f);
            float var = b * (1.0f / 512.0f) - mean * mean;
            if (var < 0.0f) var = 0.0f;
            s_sum[0] = mean;
            s_sum2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sum2[0];

    uint2 gv = gamma_u2[tid];
    uint2 bv = beta_u2[tid];
    float y0 = (x0 - mean) * inv_std * h2f((u16)(gv.x & 0xFFFFu)) + h2f((u16)(bv.x & 0xFFFFu));
    float y1 = (x1 - mean) * inv_std * h2f((u16)(gv.x >> 16))      + h2f((u16)(bv.x >> 16));
    float y2 = (x2 - mean) * inv_std * h2f((u16)(gv.y & 0xFFFFu)) + h2f((u16)(bv.y & 0xFFFFu));
    float y3 = (x3 - mean) * inv_std * h2f((u16)(gv.y >> 16))      + h2f((u16)(bv.y >> 16));
    y0 = 0.5f * y0 * (1.0f + erff(y0 * 0.7071067811865475244f));
    y1 = 0.5f * y1 * (1.0f + erff(y1 * 0.7071067811865475244f));
    y2 = 0.5f * y2 * (1.0f + erff(y2 * 0.7071067811865475244f));
    y3 = 0.5f * y3 * (1.0f + erff(y3 * 0.7071067811865475244f));
    uint2 out;
    out.x = pack_h2(y0, y1);
    out.y = pack_h2(y2, y3);
    x_u2[idx] = out;
}

// ============================================================================
// 3. LightGlue zero-allocation fused _MatchAssignment + MNN (FP16 sim -> row/col max)
//    sim_h: (B, N0, N1) FP16
//    valid0: (B, N0) u8 (optional ptr), valid1: (B, N1) u8 (optional ptr)
// ============================================================================
extern "C" __global__ void k_lg_row_lse_fp16(
    float* __restrict__ row_lse,
    const u16* __restrict__ sim_h,
    const u8* __restrict__ valid0,
    const u8* __restrict__ valid1,
    i32 N0, i32 N1
) {
    i32 i = blockIdx.x;
    i32 b = blockIdx.y;
    i32 tid = threadIdx.x;
    bool v0 = (!valid0) || (valid0[(size_t)b * (size_t)N0 + (size_t)i] != 0);
    if (!v0) {
        if (tid == 0) row_lse[(size_t)b * (size_t)N0 + (size_t)i] = -10000.0f + logf((float)N1);
        return;
    }
    const u16* row = sim_h + ((size_t)b * (size_t)N0 + (size_t)i) * (size_t)N1;
    const u8* v1_row = valid1 ? (valid1 + (size_t)b * (size_t)N1) : nullptr;

    float lm = -1e30f;
    for (i32 j = tid; j < N1; j += 256) {
        float s = (!v1_row || v1_row[j]) ? h2f(row[j]) : -10000.0f;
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
        float b2 = __shfl_down_sync(0xffu, a, 4); if (b2 > a) a = b2;
        b2 = __shfl_down_sync(0xffu, a, 2); if (b2 > a) a = b2;
        b2 = __shfl_down_sync(0xffu, a, 1); if (b2 > a) a = b2;
        if (tid == 0) sm[0] = a;
    }
    __syncthreads();
    float rmax = sm[0];

    float ls = 0.0f;
    for (i32 j = tid; j < N1; j += 256) {
        float s = (!v1_row || v1_row[j]) ? h2f(row[j]) : -10000.0f;
        ls += expf(s - rmax);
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
        if (tid == 0) row_lse[(size_t)b * (size_t)N0 + (size_t)i] = rmax + logf(a);
    }
}

extern "C" __global__ void k_lg_col_lse_fp16(
    float* __restrict__ col_lse,
    const u16* __restrict__ sim_h,
    const u8* __restrict__ valid0,
    const u8* __restrict__ valid1,
    i32 N0, i32 N1
) {
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 j = blockIdx.x * 32 + tx;
    i32 b = blockIdx.y;
    if (j >= N1) return;
    bool v1 = (!valid1) || (valid1[(size_t)b * (size_t)N1 + (size_t)j] != 0);
    if (!v1) {
        if (ty == 0) col_lse[(size_t)b * (size_t)N1 + (size_t)j] = -10000.0f + logf((float)N0);
        return;
    }
    const u16* base = sim_h + (size_t)b * (size_t)N0 * (size_t)N1 + (size_t)j;
    const u8* v0_row = valid0 ? (valid0 + (size_t)b * (size_t)N0) : nullptr;

    float lm = -1e30f;
    for (i32 i = ty; i < N0; i += 8) {
        float s = (!v0_row || v0_row[i]) ? h2f(base[(size_t)i * (size_t)N1]) : -10000.0f;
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
    for (i32 i = ty; i < N0; i += 8) {
        float s = (!v0_row || v0_row[i]) ? h2f(base[(size_t)i * (size_t)N1]) : -10000.0f;
        ls += expf(s - cmax);
    }
    sm[ty][tx] = ls;
    __syncthreads();
    if (ty == 0) {
        float ssum = sm[0][tx];
        #pragma unroll
        for (i32 k = 1; k < 8; ++k) ssum += sm[k][tx];
        col_lse[(size_t)b * (size_t)N1 + (size_t)j] = cmax + logf(ssum);
    }
}

extern "C" __global__ void k_lg_row_max_fp16(
    float* __restrict__ max0_val,
    i64* __restrict__ max0_idx,
    const u16* __restrict__ sim_h,
    const float* __restrict__ row_lse,
    const float* __restrict__ col_lse,
    const float* __restrict__ z0_ls,
    const float* __restrict__ z1_ls,
    const u8* __restrict__ valid0,
    const u8* __restrict__ valid1,
    i32 N0, i32 N1
) {
    i32 i = blockIdx.x;
    i32 b = blockIdx.y;
    i32 tid = threadIdx.x;
    size_t bi = (size_t)b * (size_t)N0 + (size_t)i;
    bool v0 = (!valid0) || (valid0[bi] != 0);
    if (!v0) {
        if (tid == 0) { max0_val[bi] = -10000.0f; max0_idx[bi] = 0; }
        return;
    }
    const u16* row = sim_h + bi * (size_t)N1;
    const float* cl_b = col_lse + (size_t)b * (size_t)N1;
    const float* z1_b = z1_ls + (size_t)b * (size_t)N1;
    const u8* v1_row = valid1 ? (valid1 + (size_t)b * (size_t)N1) : nullptr;
    float rl = row_lse[bi];
    float z0 = z0_ls[bi];

    float bv = -1e30f;
    i32 bj = 0;
    for (i32 j = tid; j < N1; j += 256) {
        float sc;
        if (!v1_row || v1_row[j]) {
            float s = h2f(row[j]);
            sc = (s - rl) + (s - cl_b[j]) + (z0 + z1_b[j]);
        } else {
            sc = -10000.0f;
        }
        if (sc > bv || (sc == bv && j < bj)) { bv = sc; bj = j; }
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
        if (tid == 0) { max0_val[bi] = v; max0_idx[bi] = (i64)j; }
    }
}

extern "C" __global__ void k_lg_col_max_fp16(
    i64* __restrict__ max1_idx,
    const u16* __restrict__ sim_h,
    const float* __restrict__ row_lse,
    const float* __restrict__ col_lse,
    const float* __restrict__ z0_ls,
    const float* __restrict__ z1_ls,
    const u8* __restrict__ valid0,
    const u8* __restrict__ valid1,
    i32 N0, i32 N1
) {
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 j = blockIdx.x * 32 + tx;
    i32 b = blockIdx.y;
    if (j >= N1) return;
    size_t bj_off = (size_t)b * (size_t)N1 + (size_t)j;
    bool v1 = (!valid1) || (valid1[bj_off] != 0);
    if (!v1) {
        if (ty == 0) max1_idx[bj_off] = 0;
        return;
    }
    const u16* base = sim_h + (size_t)b * (size_t)N0 * (size_t)N1 + (size_t)j;
    const float* rl_b = row_lse + (size_t)b * (size_t)N0;
    const float* z0_b = z0_ls + (size_t)b * (size_t)N0;
    const u8* v0_row = valid0 ? (valid0 + (size_t)b * (size_t)N0) : nullptr;
    float cl = col_lse[bj_off];
    float z1 = z1_ls[bj_off];

    float bv = -1e30f;
    i32 bi = 0;
    for (i32 i = ty; i < N0; i += 8) {
        float sc;
        if (!v0_row || v0_row[i]) {
            float s = h2f(base[(size_t)i * (size_t)N1]);
            sc = (s - rl_b[i]) + (s - cl) + (z0_b[i] + z1);
        } else {
            sc = -10000.0f;
        }
        if (sc > bv || (sc == bv && i < bi)) { bv = sc; bi = i; }
    }
    __shared__ float sv[8][32];
    __shared__ i32 si[8][32];
    sv[ty][tx] = bv; si[ty][tx] = bi;
    __syncthreads();
    if (ty == 0) {
        float m = sv[0][tx]; i32 mi = si[0][tx];
        #pragma unroll
        for (i32 k = 1; k < 8; ++k) {
            float cv = sv[k][tx]; i32 ci = si[k][tx];
            if (cv > m || (cv == m && ci < mi)) { m = cv; mi = ci; }
        }
        max1_idx[bj_off] = (i64)mi;
    }
}

// ============================================================================
// 4. SuperPoint bit-exact 2-iter 9x9 greedy NMS + border masking (r=4)
//    Block: (16, 16, 1), Grid: ((W+15)/16, (H+15)/16, B)
// ============================================================================
extern "C" __global__ void k_sp_nms_r4_pass1_fp32(
    u8* __restrict__ mask_out,
    const float* __restrict__ scores,
    i32 H, i32 W
) {
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 tid = ty * 16 + tx;
    i32 x0 = blockIdx.x * 16;
    i32 y0 = blockIdx.y * 16;
    i32 b = blockIdx.z;
    const float* sc_b = scores + (size_t)b * (size_t)H * (size_t)W;

    __shared__ float s_in[24][24];
    for (i32 idx = tid; idx < 576; idx += 256) {
        i32 r = idx / 24;
        i32 c = idx - r * 24;
        i32 gy = y0 + r - 4;
        i32 gx = x0 + c - 4;
        s_in[r][c] = (gy >= 0 && gy < H && gx >= 0 && gx < W) ? sc_b[(size_t)gy * (size_t)W + (size_t)gx] : -1e30f;
    }
    __syncthreads();

    __shared__ float s_h[24][16];
    for (i32 idx = tid; idx < 384; idx += 256) {
        i32 r = idx >> 4;
        i32 c = idx & 15;
        float m = s_in[r][c];
        #pragma unroll
        for (i32 dx = 1; dx < 9; ++dx) {
            float v = s_in[r][c + dx];
            if (v > m) m = v;
        }
        s_h[r][c] = m;
    }
    __syncthreads();

    i32 gy = y0 + ty;
    i32 gx = x0 + tx;
    if (gy < H && gx < W) {
        float m = s_h[ty][tx];
        #pragma unroll
        for (i32 dy = 1; dy < 9; ++dy) {
            float v = s_h[ty + dy][tx];
            if (v > m) m = v;
        }
        float self_v = s_in[ty + 4][tx + 4];
        mask_out[((size_t)b * (size_t)H + (size_t)gy) * (size_t)W + (size_t)gx] = (self_v == m) ? (u8)1 : (u8)0;
    }
}

extern "C" __global__ void k_sp_nms_r4_iter_fp32(
    u8* __restrict__ mask_out,
    float* __restrict__ score_out,
    const u8* __restrict__ mask_in,
    const float* __restrict__ scores,
    i32 H, i32 W, i32 border, i32 finalize
) {
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 tid = ty * 16 + tx;
    i32 x0 = blockIdx.x * 16;
    i32 y0 = blockIdx.y * 16;
    i32 b = blockIdx.z;
    size_t b_off = (size_t)b * (size_t)H * (size_t)W;
    const u8* m_b = mask_in + b_off;
    const float* sc_b = scores + b_off;

    __shared__ u8 s_m[32][32];
    for (i32 idx = tid; idx < 1024; idx += 256) {
        i32 r = idx >> 5;
        i32 c = idx & 31;
        i32 gy = y0 + r - 8;
        i32 gx = x0 + c - 8;
        s_m[r][c] = (gy >= 0 && gy < H && gx >= 0 && gx < W) ? m_b[(size_t)gy * (size_t)W + (size_t)gx] : (u8)0;
    }
    __syncthreads();

    __shared__ u8 s_mh[32][24];
    for (i32 idx = tid; idx < 768; idx += 256) {
        i32 r = idx / 24;
        i32 c = idx - r * 24;
        u8 v = 0;
        #pragma unroll
        for (i32 dx = 0; dx < 9; ++dx) v |= s_m[r][c + dx];
        s_mh[r][c] = v;
    }
    __syncthreads();

    __shared__ float s_sc[24][24];
    __shared__ u8 s_supp[16][16];
    for (i32 idx = tid; idx < 576; idx += 256) {
        i32 r = idx / 24;
        i32 c = idx - r * 24;
        u8 sup = 0;
        #pragma unroll
        for (i32 dy = 0; dy < 9; ++dy) sup |= s_mh[r + dy][c];
        if (r >= 4 && r < 20 && c >= 4 && c < 20) s_supp[r - 4][c - 4] = sup;
        i32 gy = y0 + r - 4;
        i32 gx = x0 + c - 4;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            s_sc[r][c] = sup ? 0.0f : sc_b[(size_t)gy * (size_t)W + (size_t)gx];
        } else {
            s_sc[r][c] = -1e30f;
        }
    }
    __syncthreads();

    __shared__ float s_h[24][16];
    for (i32 idx = tid; idx < 384; idx += 256) {
        i32 r = idx >> 4;
        i32 c = idx & 15;
        float m = s_sc[r][c];
        #pragma unroll
        for (i32 dx = 1; dx < 9; ++dx) {
            float v = s_sc[r][c + dx];
            if (v > m) m = v;
        }
        s_h[r][c] = m;
    }
    __syncthreads();

    i32 gy = y0 + ty;
    i32 gx = x0 + tx;
    if (gy < H && gx < W) {
        float m = s_h[ty][tx];
        #pragma unroll
        for (i32 dy = 1; dy < 9; ++dy) {
            float v = s_h[ty + dy][tx];
            if (v > m) m = v;
        }
        u8 cur_m = s_m[ty + 8][tx + 8];
        u8 sup = s_supp[ty][tx];
        u8 new_m = (s_sc[ty + 4][tx + 4] == m) ? (u8)1 : (u8)0;
        u8 out_m = cur_m | (new_m & (u8)(!sup));
        size_t o_idx = b_off + (size_t)gy * (size_t)W + (size_t)gx;
        if (finalize) {
            if (border > 0 && (gy < border || gy >= H - border || gx < border || gx >= W - border)) {
                score_out[o_idx] = -1.0f;
            } else {
                score_out[o_idx] = out_m ? scores[o_idx] : 0.0f;
            }
        } else {
            mask_out[o_idx] = out_m;
        }
    }
}

// ============================================================================
// 5. DINOv2 fused in-place residual add + LayerNorm(C) for C=768 or C=1024
//    x_u2: (M, C/4) uint2 (updated in-place: x = f2h(x + p))
//    p_u2: (M, C/4) uint2
//    h_u2: (M, C/4) uint2 (output LayerNorm(x))
//    Grid: (M, 1, 1), Block: (C/4, 1, 1)  [192 for C=768, 256 for C=1024]
// ============================================================================
extern "C" __global__ void k_dino_add_ln_fp16(
    uint2* __restrict__ x_u2,
    uint2* __restrict__ h_u2,
    const uint2* __restrict__ p_u2,
    const uint2* __restrict__ gamma_u2,
    const uint2* __restrict__ beta_u2,
    i32 C, float eps
) {
    i32 row = blockIdx.x;
    i32 tid = threadIdx.x;
    i32 c4 = C >> 2;
    size_t idx = (size_t)row * (size_t)c4 + (size_t)tid;

    uint2 xv = x_u2[idx];
    uint2 pv = p_u2[idx];
    float a0 = h2f((u16)(xv.x & 0xFFFFu)) + h2f((u16)(pv.x & 0xFFFFu));
    float a1 = h2f((u16)(xv.x >> 16))      + h2f((u16)(pv.x >> 16));
    float a2 = h2f((u16)(xv.y & 0xFFFFu)) + h2f((u16)(pv.y & 0xFFFFu));
    float a3 = h2f((u16)(xv.y >> 16))      + h2f((u16)(pv.y >> 16));

    u16 h0 = f2h(a0), h1 = f2h(a1), h2 = f2h(a2), h3 = f2h(a3);
    uint2 xnew;
    xnew.x = (u32)h0 | ((u32)h1 << 16);
    xnew.y = (u32)h2 | ((u32)h3 << 16);
    x_u2[idx] = xnew;

    float x0 = h2f(h0), x1 = h2f(h1), x2 = h2f(h2), x3 = h2f(h3);
    float sum = x0 + x1 + x2 + x3;
    float sum2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        sum2 += __shfl_down_sync(0xffffffffu, sum2, off);
    }
    __shared__ float s_sum[8], s_sum2[8];
    i32 nwarps = c4 >> 5;
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
        s_sum2[tid >> 5] = sum2;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (i32 w = 0; w < nwarps; ++w) { ts += s_sum[w]; ts2 += s_sum2[w]; }
        float inv_c = 1.0f / (float)C;
        float mean = ts * inv_c;
        float var = ts2 * inv_c - mean * mean;
        if (var < 0.0f) var = 0.0f;
        s_sum[0] = mean;
        s_sum2[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sum2[0];

    uint2 gv = gamma_u2[tid];
    uint2 bv = beta_u2[tid];
    float y0 = (x0 - mean) * inv_std * h2f((u16)(gv.x & 0xFFFFu)) + h2f((u16)(bv.x & 0xFFFFu));
    float y1 = (x1 - mean) * inv_std * h2f((u16)(gv.x >> 16))      + h2f((u16)(bv.x >> 16));
    float y2 = (x2 - mean) * inv_std * h2f((u16)(gv.y & 0xFFFFu)) + h2f((u16)(bv.y & 0xFFFFu));
    float y3 = (x3 - mean) * inv_std * h2f((u16)(gv.y >> 16))      + h2f((u16)(bv.y >> 16));
    uint2 hout;
    hout.x = pack_h2(y0, y1);
    hout.y = pack_h2(y2, y3);
    h_u2[idx] = hout;
}
"""

_LG_SP_KERNEL_NAMES = (
    "k_lg_rope_qk_fp16",
    "k_lg_ln512_gelu_fp16",
    "k_lg_row_lse_fp16",
    "k_lg_col_lse_fp16",
    "k_lg_row_max_fp16",
    "k_lg_col_max_fp16",
    "k_sp_nms_r4_pass1_fp32",
    "k_sp_nms_r4_iter_fp32",
    "k_dino_add_ln_fp16",
)
_CACHE_KEY = "lg_sp_v1"

_KERN_CACHE: dict[int, dict[str, ctypes.c_void_p] | None] = {}
_KERN_LOCK = threading.Lock()


def get_lg_sp_kernels(device: torch.device) -> dict[str, ctypes.c_void_p] | None:
    if device.type != "cuda":
        return None
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    if dev_idx in _KERN_CACHE:
        return _KERN_CACHE[dev_idx]
    with _KERN_LOCK:
        if dev_idx in _KERN_CACHE:
            return _KERN_CACHE[dev_idx]
        kerns = compile_kernels(_CACHE_KEY, _LG_SP_CUDA_SRC, _LG_SP_KERNEL_NAMES, device)
        _KERN_CACHE[dev_idx] = kerns
        return kerns


def lg_rope_qk_fp16(
    kerns: dict[str, ctypes.c_void_p], qkv_raw: torch.Tensor, enc: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, _ = qkv_raw.shape
    q_out = torch.empty((b, num_heads, n, head_dim), device=qkv_raw.device, dtype=torch.float16)
    k_out = torch.empty((b, num_heads, n, head_dim), device=qkv_raw.device, dtype=torch.float16)
    d2 = head_dim >> 1
    launch_kernel(
        kerns["k_lg_rope_qk_fp16"],
        (n, b, 1),
        (num_heads * d2, 1, 1),
        (
            ctypes.c_void_p(q_out.data_ptr()),
            ctypes.c_void_p(k_out.data_ptr()),
            ctypes.c_void_p(qkv_raw.data_ptr()),
            ctypes.c_void_p(enc.data_ptr()),
            ctypes.c_int(b),
            ctypes.c_int(n),
            ctypes.c_int(num_heads),
            ctypes.c_int(d2),
        ),
        qkv_raw.device,
    )
    return q_out, k_out


def lg_ln512_gelu_inplace_fp16(
    kerns: dict[str, ctypes.c_void_p], x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float
) -> torch.Tensor:
    m = x.numel() // 512
    launch_kernel(
        kerns["k_lg_ln512_gelu_fp16"],
        (m, 1, 1),
        (128, 1, 1),
        (
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(gamma.data_ptr()),
            ctypes.c_void_p(beta.data_ptr()),
            ctypes.c_float(float(eps)),
        ),
        x.device,
    )
    return x


def lg_assign_mnn_fp16(
    kerns: dict[str, ctypes.c_void_p],
    sim_h: torch.Tensor,
    z0_ls: torch.Tensor,
    z1_ls: torch.Tensor,
    valid0: torch.Tensor | None,
    valid1: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n0, n1 = sim_h.shape
    dev = sim_h.device
    row_lse = torch.empty((b, n0), device=dev, dtype=torch.float32)
    col_lse = torch.empty((b, n1), device=dev, dtype=torch.float32)
    max0_val = torch.empty((b, n0), device=dev, dtype=torch.float32)
    max0_idx = torch.empty((b, n0), device=dev, dtype=torch.int64)
    max1_idx = torch.empty((b, n1), device=dev, dtype=torch.int64)

    v0_ptr = ctypes.c_void_p(valid0.data_ptr() if valid0 is not None else 0)
    v1_ptr = ctypes.c_void_p(valid1.data_ptr() if valid1 is not None else 0)
    sim_ptr = ctypes.c_void_p(sim_h.data_ptr())
    rl_ptr = ctypes.c_void_p(row_lse.data_ptr())
    cl_ptr = ctypes.c_void_p(col_lse.data_ptr())
    z0_ptr = ctypes.c_void_p(z0_ls.data_ptr())
    z1_ptr = ctypes.c_void_p(z1_ls.data_ptr())
    c_n0, c_n1 = ctypes.c_int(n0), ctypes.c_int(n1)

    launch_kernel(
        kerns["k_lg_row_lse_fp16"], (n0, b, 1), (256, 1, 1),
        (rl_ptr, sim_ptr, v0_ptr, v1_ptr, c_n0, c_n1), dev,
    )
    launch_kernel(
        kerns["k_lg_col_lse_fp16"], ((n1 + 31) // 32, b, 1), (32, 8, 1),
        (cl_ptr, sim_ptr, v0_ptr, v1_ptr, c_n0, c_n1), dev,
    )
    launch_kernel(
        kerns["k_lg_row_max_fp16"], (n0, b, 1), (256, 1, 1),
        (ctypes.c_void_p(max0_val.data_ptr()), ctypes.c_void_p(max0_idx.data_ptr()),
         sim_ptr, rl_ptr, cl_ptr, z0_ptr, z1_ptr, v0_ptr, v1_ptr, c_n0, c_n1), dev,
    )
    launch_kernel(
        kerns["k_lg_col_max_fp16"], ((n1 + 31) // 32, b, 1), (32, 8, 1),
        (ctypes.c_void_p(max1_idx.data_ptr()),
         sim_ptr, rl_ptr, cl_ptr, z0_ptr, z1_ptr, v0_ptr, v1_ptr, c_n0, c_n1), dev,
    )
    return max0_val, max0_idx, max1_idx


def sp_nms_r4_border_fp32(
    kerns: dict[str, ctypes.c_void_p], scores: torch.Tensor, border: int
) -> torch.Tensor:
    b, h, w = scores.shape
    dev = scores.device
    m0 = torch.empty((b, h, w), device=dev, dtype=torch.uint8)
    m1 = torch.empty((b, h, w), device=dev, dtype=torch.uint8)
    out = torch.empty((b, h, w), device=dev, dtype=torch.float32)
    gx, gy = (w + 15) // 16, (h + 15) // 16
    c_h, c_w, c_b = ctypes.c_int(h), ctypes.c_int(w), ctypes.c_int(border)
    s_ptr = ctypes.c_void_p(scores.data_ptr())
    m0_ptr = ctypes.c_void_p(m0.data_ptr())
    m1_ptr = ctypes.c_void_p(m1.data_ptr())
    o_ptr = ctypes.c_void_p(out.data_ptr())
    null_p = ctypes.c_void_p(0)

    launch_kernel(
        kerns["k_sp_nms_r4_pass1_fp32"], (gx, gy, b), (16, 16, 1),
        (m0_ptr, s_ptr, c_h, c_w), dev,
    )
    launch_kernel(
        kerns["k_sp_nms_r4_iter_fp32"], (gx, gy, b), (16, 16, 1),
        (m1_ptr, null_p, m0_ptr, s_ptr, c_h, c_w, c_b, ctypes.c_int(0)), dev,
    )
    launch_kernel(
        kerns["k_sp_nms_r4_iter_fp32"], (gx, gy, b), (16, 16, 1),
        (null_p, o_ptr, m1_ptr, s_ptr, c_h, c_w, c_b, ctypes.c_int(1)), dev,
    )
    return out


def dino_add_ln_fp16(
    kerns: dict[str, ctypes.c_void_p],
    x: torch.Tensor,
    p: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    h_out: torch.Tensor | None = None,
) -> torch.Tensor:
    c = int(x.shape[-1])
    m = x.numel() // c
    if h_out is None:
        h_out = torch.empty_like(x)
    launch_kernel(
        kerns["k_dino_add_ln_fp16"],
        (m, 1, 1),
        (c >> 2, 1, 1),
        (
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(h_out.data_ptr()),
            ctypes.c_void_p(p.data_ptr()),
            ctypes.c_void_p(gamma.data_ptr()),
            ctypes.c_void_p(beta.data_ptr()),
            ctypes.c_int(c),
            ctypes.c_float(float(eps)),
        ),
        x.device,
    )
    return h_out
