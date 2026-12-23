"""Batched GPU-parallel self-synchronizing Baseline 4:2:0 JPEG RGB ROI & 1/8-scale decoder.

Pure NVRTC / PTX CUDA via ctypes (no nvcc, no g++):
  - GPU-side FF00->FF unstuffing (zero CPU unstuff bottleneck!)
  - Multi-image batched self-synchronizing Huffman decode (1 sync across whole batch!)
  - 3-component (Y, Cb, Cr) DC prefix sums
  - Per-image ROI-only AC write + 8x8 IDCT + libjpeg-turbo fancy [9,3,3,1]/16 chroma upsample -> RGB uint8
  - Batched 1/8-scale DC-only RGB decode directly into GPU uint8 batch tensor (for Tier0a!)
  - Automatic fallback to CPU OpenCV on any non-4:2:0 / progressive / RST / corrupt input.
"""
from __future__ import annotations

import ctypes
import os
import threading
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .gpu_cache import get_jpeg_hdr_cache, get_pin_holder, get_raw_jpeg_bytes, is_high_vram
from .nvrtc_loader import compile_kernels, launch_kernel

_ZZ = (
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
)

# Matches CUDA struct Tab exactly (1424 bytes)
_TAB_DTYPE = np.dtype([
    ("lut", "<u2", (512,)),
    ("maxcode", "<i4", (18,)),
    ("valoff", "<i4", (18,)),
    ("val", "u1", (256,)),
])
assert _TAB_DTYPE.itemsize == 1424


@dataclass
class JpegHeader420:
    width: int
    height: int
    mcux: int
    mcuy: int
    nblocks: int
    ecs_offset: int
    tabs_bytes: bytes  # 6 * 1424 bytes: [dc0, ac0, dc1, ac1, dc2, ac2]
    qt_f32: np.ndarray  # [3, 64] float32 in natural 8x8 order (Y, Cb, Cr)


def _build_huff_tab(bits: bytes, vals: bytes) -> np.ndarray | None:
    arr = np.zeros(1, dtype=_TAB_DTYPE)
    t = arr[0]
    nv = len(vals)
    if nv > 256:
        return None
    t["val"][:nv] = np.frombuffer(vals, dtype=np.uint8)
    code = 0
    k = 0
    for l in range(1, 17):
        n = bits[l - 1]
        t["maxcode"][l] = -1
        if n:
            t["valoff"][l] = k - code
            for _ in range(n):
                if code >= (1 << l) or k >= nv:
                    return None
                if l <= 9:
                    shift = 9 - l
                    lo = code << shift
                    hi = (code + 1) << shift
                    t["lut"][lo:hi] = (l << 8) | vals[k]
                k += 1
                code += 1
            t["maxcode"][l] = code - 1
        code <<= 1
    if k != nv:
        return None
    return arr


def parse_jpeg_420(data: bytes) -> JpegHeader420 | None:
    """Parse JPEG header up to SOS. Returns JpegHeader420 iff baseline 8-bit 4:2:0 YCbCr DRI=0."""
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    hbits: list[bytes | None] = [None] * 8
    hvals: list[bytes | None] = [None] * 8
    qts: list[np.ndarray | None] = [None] * 4
    cid = [0, 0, 0]
    chs = [0, 0, 0]
    cvs = [0, 0, 0]
    cq = [0, 0, 0]
    width = height = 0
    sof = False
    adobe_rgb = False
    i = 2
    while i + 4 <= n:
        if data[i] != 0xFF:
            return None
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0xD8 or (0xD0 <= m <= 0xD7):
            i += 2
            continue
        L = (data[i + 2] << 8) | data[i + 3]
        if L < 2 or i + 2 + L > n:
            return None
        p_off = i + 4
        length = L - 2
        if m == 0xC0 or m == 0xC1:
            if length < 6 or data[p_off] != 8:
                return None
            height = (data[p_off + 1] << 8) | data[p_off + 2]
            width = (data[p_off + 3] << 8) | data[p_off + 4]
            ncomp = data[p_off + 5]
            if ncomp != 3 or length < 15 or width == 0 or height == 0:
                return None
            for c in range(3):
                cid[c] = data[p_off + 6 + 3 * c]
                chs[c] = data[p_off + 7 + 3 * c] >> 4
                cvs[c] = data[p_off + 7 + 3 * c] & 15
                cq[c] = data[p_off + 8 + 3 * c]
                if cq[c] > 3:
                    return None
            if (chs[0], cvs[0], chs[1], cvs[1], chs[2], cvs[2]) != (2, 2, 1, 1, 1, 1):
                return None
            if cid[0] == ord("R") and cid[1] == ord("G") and cid[2] == ord("B"):
                return None
            sof = True
        elif (0xC2 <= m <= 0xCF and m != 0xC4 and m != 0xC8) or m == 0xCC:
            return None
        elif m == 0xEE:
            if length >= 12 and data[p_off : p_off + 5] == b"Adobe" and data[p_off + 11] == 0:
                adobe_rgb = True
        elif m == 0xC4:
            o = 0
            while o < length:
                if o + 17 > length:
                    return None
                tc = data[p_off + o] >> 4
                th = data[p_off + o] & 15
                if tc > 1 or th > 3:
                    return None
                bits = data[p_off + o + 1 : p_off + o + 17]
                nv = sum(bits)
                if nv > 256 or o + 17 + nv > length:
                    return None
                slot = tc * 4 + th
                hbits[slot] = bits
                hvals[slot] = data[p_off + o + 17 : p_off + o + 17 + nv]
                o += 17 + nv
        elif m == 0xDB:
            o = 0
            while o < length:
                pq = data[p_off + o] >> 4
                tq = data[p_off + o] & 15
                if tq > 3 or pq > 1 or o + 1 + 64 * (pq + 1) > length:
                    return None
                if pq == 0:
                    q_arr = np.frombuffer(data, dtype=np.uint8, count=64, offset=p_off + o + 1).astype(np.float32)
                else:
                    q_arr = np.frombuffer(data, dtype=">u2", count=64, offset=p_off + o + 1).astype(np.float32)
                qts[tq] = q_arr
                o += 1 + 64 * (pq + 1)
        elif m == 0xDD:
            if length < 2 or ((data[p_off] << 8) | data[p_off + 1]) != 0:
                return None
        elif m == 0xDA:
            if not sof or adobe_rgb or length < 10:
                return None
            ns = data[p_off]
            if ns != 3:
                return None
            q_off = p_off + 1 + 2 * ns
            if data[q_off] != 0 or data[q_off + 1] != 63 or data[q_off + 2] != 0:
                return None
            tab_list: list[np.ndarray] = []
            qt_out = np.zeros((3, 64), dtype=np.float32)
            for s in range(3):
                c_id = data[p_off + 1 + 2 * s]
                if c_id != cid[s]:
                    return None
                td = data[p_off + 2 + 2 * s] >> 4
                ta = data[p_off + 2 + 2 * s] & 15
                if td > 3 or ta > 3 or hbits[td] is None or hbits[4 + ta] is None:
                    return None
                q_src = qts[cq[s]]
                if q_src is None:
                    return None
                for k_zz in range(64):
                    qt_out[s, _ZZ[k_zz]] = q_src[k_zz]
                t_dc = _build_huff_tab(hbits[td], hvals[td])
                t_ac = _build_huff_tab(hbits[4 + ta], hvals[4 + ta])
                if t_dc is None or t_ac is None:
                    return None
                tab_list.append(t_dc)
                tab_list.append(t_ac)
            mcux = (width + 15) // 16
            mcuy = (height + 15) // 16
            return JpegHeader420(
                width=width,
                height=height,
                mcux=mcux,
                mcuy=mcuy,
                nblocks=mcux * mcuy * 6,
                ecs_offset=i + 2 + L,
                tabs_bytes=b"".join(t.tobytes() for t in tab_list),
                qt_f32=qt_out,
            )
        i += 2 + L
    return None


_GJPEG_BATCH_CUDA_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned int u32;
typedef int i32;
typedef long long i64;
typedef unsigned long long u64;

static const int SEG_BITS = 4096;
static const int TPB = 256;
static const int BUFW = 72;

struct Tab {
    u16 lut[512];
    i32 maxcode[18];
    i32 valoff[18];
    u8 val[256];
};

struct St {
    u32 pos;
    i32 c;
    i32 z;
};

__constant__ u8 c_zz[64] = {
    0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
   12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
   58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

__constant__ float c_cos[8][8] = {
    {  0.35355339f,  0.49039264f,  0.46193977f,  0.41573481f,  0.35355339f,  0.27778512f,  0.19134172f,  0.09754516f },
    {  0.35355339f,  0.41573481f,  0.19134172f, -0.09754516f, -0.35355339f, -0.49039264f, -0.46193977f, -0.27778512f },
    {  0.35355339f,  0.27778512f, -0.19134172f, -0.49039264f, -0.35355339f,  0.09754516f,  0.46193977f,  0.41573481f },
    {  0.35355339f,  0.09754516f, -0.46193977f, -0.27778512f,  0.35355339f,  0.41573481f, -0.19134172f, -0.49039264f },
    {  0.35355339f, -0.09754516f, -0.46193977f,  0.27778512f,  0.35355339f, -0.41573481f, -0.19134172f,  0.49039264f },
    {  0.35355339f, -0.27778512f, -0.19134172f,  0.49039264f, -0.35355339f, -0.09754516f,  0.46193977f, -0.41573481f },
    {  0.35355339f, -0.41573481f,  0.19134172f,  0.09754516f, -0.35355339f,  0.49039264f, -0.46193977f,  0.27778512f },
    {  0.35355339f, -0.49039264f,  0.46193977f, -0.41573481f,  0.35355339f, -0.27778512f,  0.19134172f, -0.09754516f }
};

__device__ __forceinline__ int blk_comp(int c) { return (c < 4) ? 0 : (c - 3); }
__device__ __forceinline__ u32 bswap32(u32 x) { return __byte_perm(x, 0, 0x0123); }

template <class T>
__device__ T block_exscan(T v, T* ws) {
    T incl = v;
    for (int o = 1; o < 32; o <<= 1) {
        T u = __shfl_up_sync(0xffffffffu, incl, o);
        if ((threadIdx.x & 31) >= o) incl += u;
    }
    if ((threadIdx.x & 31) == 31) ws[threadIdx.x >> 5] = incl;
    __syncthreads();
    if (threadIdx.x < 32) {
        T w = (threadIdx.x < (blockDim.x >> 5)) ? ws[threadIdx.x] : 0;
        T iv = w;
        for (int o = 1; o < 32; o <<= 1) {
            T u = __shfl_up_sync(0xffffffffu, iv, o);
            if (threadIdx.x >= o) iv += u;
        }
        ws[threadIdx.x] = iv - w;
    }
    __syncthreads();
    return ws[threadIdx.x >> 5] + incl - v;
}

// ---------- GPU-side 3-pass multi-block coalesced FF00->FF unstuffing ----------
// Splits each image's raw ECS into 8 KB chunks across thousands of blocks for peak DRAM bandwidth.
static const int UCHUNK = 8192;

extern "C" __global__ void k_unstuff_count_chunks(
    const u8* __restrict__ raw_buf,
    const i64* __restrict__ raw_offs,
    const i32* __restrict__ raw_lens,
    const i32* __restrict__ chunk_img,
    const i32* __restrict__ chunk_local,
    i32* __restrict__ chunk_keep,
    i32* __restrict__ chunk_stop
) {
    int cid = blockIdx.x;
    int tid = threadIdx.x;
    int img = chunk_img[cid];
    int c_start = chunk_local[cid] * UCHUNK;
    int n = raw_lens[img];
    int c_len = min(UCHUNK, n - c_start);
    const u8* src = raw_buf + raw_offs[img];

    __shared__ u8 s_in[UCHUNK + 2];
    __shared__ int s_stop;
    if (tid == 0) {
        s_stop = c_len;
        s_in[0] = (c_start > 0) ? src[c_start - 1] : (u8)0x00;
        s_in[1 + c_len] = (c_start + c_len < n) ? src[c_start + c_len] : (u8)0xD9;
    }
    for (int i = tid; i < c_len; i += 256) {
        s_in[1 + i] = src[c_start + i];
    }
    __syncthreads();

    int local_stop = c_len;
    for (int i = tid; i < c_len; i += 256) {
        if (s_in[1 + i] == 0xFF) {
            u8 nxt = s_in[2 + i];
            if (nxt != 0x00 && nxt != 0xFF) {
                local_stop = i;
                break;
            }
        }
    }
    if (local_stop < c_len) atomicMin(&s_stop, local_stop);
    __syncthreads();

    int lim = s_stop;
    int keep = 0;
    for (int i = tid; i < lim; i += 256) {
        u8 b = s_in[1 + i];
        bool drop = (b == 0x00 && s_in[i] == 0xFF) || (b == 0xFF && s_in[2 + i] == 0xFF);
        if (!drop) keep++;
    }
    __shared__ int ws[32];
    int ex = block_exscan<int>(keep, ws);
    if (tid == 255) {
        chunk_keep[cid] = ex + keep;
        chunk_stop[cid] = (lim < c_len) ? (c_start + lim) : n;
    }
}

extern "C" __global__ void k_unstuff_prefix_imgs(
    const u8* __restrict__ raw_buf,
    u8* __restrict__ dst_buf,
    const i64* __restrict__ raw_offs,
    const i32* __restrict__ raw_lens,
    const i64* __restrict__ dst_offs,
    const i32* __restrict__ img_chunk0,
    const i32* __restrict__ img_nchunks,
    const i32* __restrict__ chunk_keep,
    const i32* __restrict__ chunk_stop,
    i32* __restrict__ chunk_out_off,
    i32* __restrict__ img_ecs_end,
    i32* __restrict__ out_nbytes,
    i32* __restrict__ err
) {
    int img = blockIdx.x;
    int tid = threadIdx.x;
    int c0 = img_chunk0[img];
    int nc = img_nchunks[img];
    int n = raw_lens[img];

    __shared__ int s_end;
    if (tid == 0) s_end = n;
    __syncthreads();
    for (int i = tid; i < nc; i += 256) {
        int st = chunk_stop[c0 + i];
        if (st < n) atomicMin(&s_end, st);
    }
    __syncthreads();

    int ecs_end = s_end;
    int stop_chunk = (ecs_end < n) ? (ecs_end / UCHUNK) : nc;
    const u8* src = raw_buf + raw_offs[img];
    if (ecs_end + 1 < n && src[ecs_end] == 0xFF && src[ecs_end + 1] >= 0xD0 && src[ecs_end + 1] <= 0xD7) {
        if (tid == 0) {
            err[img] = 1;
            img_ecs_end[img] = 0;
            out_nbytes[img] = 0;
        }
        return;
    }

    int per = (nc + 255) / 256;
    int a = tid * per;
    int e = min(nc, a + per);
    int s = 0;
    for (int i = a; i < e; ++i) {
        s += (i <= stop_chunk) ? chunk_keep[c0 + i] : 0;
    }
    __shared__ int ws[32];
    int r = block_exscan<int>(s, ws);
    for (int i = a; i < e; ++i) {
        chunk_out_off[c0 + i] = r;
        if (i <= stop_chunk) r += chunk_keep[c0 + i];
    }
    if (tid == 255) {
        img_ecs_end[img] = ecs_end;
        out_nbytes[img] = r;
        u8* dst = dst_buf + dst_offs[img] + r;
        for (int k = 0; k < 20; ++k) dst[k] = 0;
    }
}

extern "C" __global__ void k_unstuff_scatter_chunks(
    const u8* __restrict__ raw_buf,
    u8* __restrict__ dst_buf,
    const i64* __restrict__ raw_offs,
    const i32* __restrict__ raw_lens,
    const i64* __restrict__ dst_offs,
    const i32* __restrict__ img_ecs_end,
    const i32* __restrict__ chunk_img,
    const i32* __restrict__ chunk_local,
    const i32* __restrict__ chunk_out_off,
    const i32* __restrict__ err
) {
    int cid = blockIdx.x;
    int tid = threadIdx.x;
    int img = chunk_img[cid];
    if (err[img] != 0) return;
    int ecs_end = img_ecs_end[img];
    int c_start = chunk_local[cid] * UCHUNK;
    if (c_start >= ecs_end) return;

    int n = raw_lens[img];
    int c_len = min(UCHUNK, ecs_end - c_start);
    const u8* src = raw_buf + raw_offs[img];

    __shared__ u8 s_in[UCHUNK + 2];
    __shared__ u8 s_out[UCHUNK];
    if (tid == 0) {
        s_in[0] = (c_start > 0) ? src[c_start - 1] : (u8)0x00;
        s_in[1 + c_len] = (c_start + c_len < n) ? src[c_start + c_len] : (u8)0xD9;
    }
    for (int i = tid; i < c_len; i += 256) {
        s_in[1 + i] = src[c_start + i];
    }
    __syncthreads();

    int per = (c_len + 255) / 256;
    int a = tid * per;
    int e = min(c_len, a + per);
    int keep = 0;
    for (int i = a; i < e; ++i) {
        u8 b = s_in[1 + i];
        bool drop = (b == 0x00 && s_in[i] == 0xFF) || (b == 0xFF && s_in[2 + i] == 0xFF);
        if (!drop) keep++;
    }
    __shared__ int ws[32];
    int pos = block_exscan<int>(keep, ws);
    for (int i = a; i < e; ++i) {
        u8 b = s_in[1 + i];
        bool drop = (b == 0x00 && s_in[i] == 0xFF) || (b == 0xFF && s_in[2 + i] == 0xFF);
        if (!drop) s_out[pos++] = b;
    }
    __shared__ int s_tot;
    if (tid == 255) s_tot = pos;
    __syncthreads();

    int tot = s_tot;
    u8* dst = dst_buf + dst_offs[img] + chunk_out_off[cid];
    for (int i = tid; i < tot; i += 256) {
        dst[i] = s_out[i];
    }
}

struct BR {
    const u32* w;
    u32 wi;
    u64 x;
    __device__ __forceinline__ void seek(u32 pos) {
        wi = pos >> 5;
        x = ((u64)bswap32(__ldg(w + wi)) << 32) | bswap32(__ldg(w + wi + 1));
    }
    __device__ __forceinline__ u32 peek(u32 pos) {
        u32 i = pos >> 5;
        if (i != wi) {
            if (i == wi + 1) x = (x << 32) | bswap32(__ldg(w + i + 1));
            else x = ((u64)bswap32(__ldg(w + i)) << 32) | bswap32(__ldg(w + i + 1));
            wi = i;
        }
        return (u32)(x >> (32 - (pos & 31)));
    }
};

__device__ __forceinline__ int huff(const Tab& t, u32 p32, int& len) {
    u32 e = t.lut[p32 >> 23];
    if (e) { len = e >> 8; return e & 255; }
    u32 p16 = p32 >> 16;
    #pragma unroll 1
    for (int l = 10; l <= 16; l++) {
        int code = (int)(p16 >> (16 - l));
        if (code <= t.maxcode[l]) { len = l; return t.val[code + t.valoff[l]]; }
    }
    len = 0;
    return -1;
}

__device__ __forceinline__ int extend_bits(u32 v, int s) {
    return v < (1u << (s - 1)) ? (int)v - (1 << s) + 1 : (int)v;
}

__device__ __forceinline__ void load_tabs(const Tab* g_tabs, Tab* s_tabs) {
    const u32* src = (const u32*)g_tabs;
    u32* dst = (u32*)s_tabs;
    int nw = (6 * (int)sizeof(Tab)) / 4;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) dst[i] = src[i];
}

// Per-image metadata array layout (all int64 / int32 arrays indexed by img):
//   words_byte_off[img] (4-byte aligned), nbits[img], sub0[img], nsub[img],
//   nblocks[img], nmcu[img], mcux[img], dcd_y0[img], dcd_c0[img],
//   coef_mcu0[img], mcu_x0[img], mcu_y0[img], box_mcux[img], box_mcuy[img]

extern "C" __global__ void k_init_batch_420(
    const i32* __restrict__ blk_img,
    const i32* __restrict__ blk_sub,
    const i32* __restrict__ img_sub0,
    const i32* __restrict__ img_nsub,
    St* __restrict__ ent,
    u8* __restrict__ active
) {
    int img = blk_img[blockIdx.x];
    int j = blk_sub[blockIdx.x] + threadIdx.x;
    if (j >= img_nsub[img]) return;
    int g = img_sub0[img] + j;
    ent[g] = {(u32)j * SEG_BITS, 0, 0};
    active[g] = 1;
}

extern "C" __global__ void __launch_bounds__(TPB) k_sync_batch_420(
    const u8* __restrict__ dst_buf,
    const i64* __restrict__ img_word_off,
    const u32* __restrict__ img_nbits,
    const Tab* __restrict__ all_tabs,
    const i32* __restrict__ blk_img,
    const i32* __restrict__ blk_sub,
    const i32* __restrict__ img_sub0,
    const i32* __restrict__ img_nsub,
    const St* __restrict__ ent,
    St* __restrict__ ext,
    i32* __restrict__ cnt,
    const u8* __restrict__ active
) {
    __shared__ Tab s_tabs[6];
    int img = blk_img[blockIdx.x];
    int j = blk_sub[blockIdx.x] + threadIdx.x;
    int nsub = img_nsub[img];
    int g = img_sub0[img] + j;
    bool act = (j < nsub) && (active[g] != 0);
    if (!__syncthreads_or(act)) return;
    load_tabs(all_tabs + img * 6, s_tabs);
    __syncthreads();
    if (!act) return;

    u32 nbits = img_nbits[img];
    St s = ent[g];
    u32 end = (u32)(j + 1) * SEG_BITS;
    if (end > nbits) end = nbits;
    BR br;
    br.w = reinterpret_cast<const u32*>(dst_buf + img_word_off[img]);
    br.seek(s.pos);
    u32 pos = s.pos;
    int c = s.c, z = s.z;
    int nblk = 0;
    const Tab* tdc = &s_tabs[2 * blk_comp(c)];
    while (pos < end) {
        u32 p = br.peek(pos);
        int len;
        if (z == 0) {
            int sym = huff(tdc[0], p, len);
            if (len == 0 || sym > 11) { pos += 1; continue; }
            pos += len + sym;
            z = 1;
        } else {
            int rs = huff(tdc[1], p, len);
            if (len == 0) { pos += 1; continue; }
            int r = rs >> 4, sz = rs & 15;
            pos += len + sz;
            if (sz == 0) z = (r == 15) ? (z + 16) : 64;
            else z = (z + r > 63) ? 64 : (z + r + 1);
        }
        if (z >= 64) {
            z = 0;
            nblk++;
            if (++c == 6) c = 0;
            tdc = &s_tabs[2 * blk_comp(c)];
        }
    }
    ext[g] = {pos, c, z};
    cnt[g] = nblk;
}

extern "C" __global__ void k_link_batch_420(
    const i32* __restrict__ blk_img,
    const i32* __restrict__ blk_sub,
    const i32* __restrict__ img_sub0,
    const i32* __restrict__ img_nsub,
    St* __restrict__ ent,
    const St* __restrict__ ext,
    u8* __restrict__ active,
    i32* __restrict__ changed_any
) {
    int img = blk_img[blockIdx.x];
    int j = blk_sub[blockIdx.x] + threadIdx.x;
    if (j >= img_nsub[img]) return;
    int g = img_sub0[img] + j;
    if (j == 0) { active[g] = 0; return; }
    St w = ext[g - 1], e = ent[g];
    bool ch = (w.pos != e.pos) || (w.c != e.c) || (w.z != e.z);
    active[g] = ch ? 1 : 0;
    if (ch) {
        ent[g] = w;
        *changed_any = 1;
    }
}

extern "C" __global__ void k_scan_cnt_batch_420(
    const i32* __restrict__ img_sub0,
    const i32* __restrict__ img_nsub,
    const i32* __restrict__ cnt,
    i64* __restrict__ base
) {
    int img = blockIdx.x;
    int sub0 = img_sub0[img];
    int n = img_nsub[img];
    __shared__ i64 ws[32];
    int per = (n + blockDim.x - 1) / blockDim.x;
    int a = threadIdx.x * per;
    int e = min(n, a + per);
    i64 s = 0;
    for (int i = a; i < e; i++) s += cnt[sub0 + i];
    i64 r = block_exscan<i64>(s, ws);
    for (int i = a; i < e; i++) {
        base[sub0 + i] = r;
        r += cnt[sub0 + i];
    }
}

extern "C" __global__ void __launch_bounds__(TPB) k_decode_batch_420(
    const u8* __restrict__ dst_buf,
    const i64* __restrict__ img_word_off,
    const u32* __restrict__ img_nbits,
    const Tab* __restrict__ all_tabs,
    const i32* __restrict__ blk_img,
    const i32* __restrict__ blk_sub,
    const i32* __restrict__ img_sub0,
    const i32* __restrict__ img_nsub,
    const i64* __restrict__ img_nblocks,
    const i32* __restrict__ img_mcux,
    const i32* __restrict__ img_mcu_x0,
    const i32* __restrict__ img_mcu_y0,
    const i32* __restrict__ img_box_mcux,
    const i32* __restrict__ img_box_mcuy,
    const i64* __restrict__ img_coef_mcu0,
    const i64* __restrict__ img_dcd_c0,
    const St* __restrict__ ent,
    const i64* __restrict__ base,
    int write_ac,
    const float* __restrict__ all_qt,
    i16* __restrict__ coef,
    i32* __restrict__ dcd_y,
    i32* __restrict__ dcd_cb,
    i32* __restrict__ dcd_cr,
    i32* __restrict__ err,
    i32* __restrict__ done
) {
    static const float c_w2[8] = {
        1.0f, 0.90612745f, 0.0f, -0.31818965f, 0.0f, 0.21260752f, 0.0f, -0.18023996f
    };
    __shared__ Tab s_tabs[6];
    __shared__ __align__(16) i16 s_buf[TPB * BUFW];
    int img = blk_img[blockIdx.x];
    load_tabs(all_tabs + img * 6, s_tabs);
    __syncthreads();

    int j = blk_sub[blockIdx.x] + threadIdx.x;
    if (j >= img_nsub[img]) return;
    if (err[img]) return;
    int g = img_sub0[img] + j;
    i64 nblocks = img_nblocks[img];
    i64 blk = base[g];
    if (blk >= nblocks) return;

    u32 nbits = img_nbits[img];
    St s = ent[g];
    u32 end = (u32)(j + 1) * SEG_BITS;
    if (end > nbits) end = nbits;

    int mcux = img_mcux[img];
    int mx0 = img_mcu_x0[img], my0 = img_mcu_y0[img];
    int bmx = img_box_mcux[img], bmy = img_box_mcuy[img];
    i64 coef_base = img_coef_mcu0[img];
    i64 c0 = img_dcd_c0[img];
    i32* dy = dcd_y + c0 * 4;
    i32* dcb = dcd_cb + c0;
    i32* dcr = dcd_cr + c0;
    const float* qt_img = (write_ac >= 2) ? (all_qt + (i64)img * 192) : 0;

    BR br;
    br.w = reinterpret_cast<const u32*>(dst_buf + img_word_off[img]);
    br.seek(s.pos);
    u32 pos = s.pos;
    int c = s.c, z = s.z;
    bool own = (z == 0);
    const Tab* tdc = &s_tabs[2 * blk_comp(c)];
    int mcu = (int)(blk / 6);
    float s_eo = 0.0f, s_oe = 0.0f, s_oo = 0.0f;

    auto calc_slot = [&](int m_idx) -> i64 {
        if (write_ac != 1) return -1;
        int my = m_idx / mcux;
        int mx = m_idx - my * mcux;
        if (mx >= mx0 && mx < mx0 + bmx && my >= my0 && my < my0 + bmy) {
            return coef_base + (i64)(my - my0) * bmx + (mx - mx0);
        }
        return -1;
    };

    i64 slot = calc_slot(mcu);
    i16* buf = s_buf + threadIdx.x * BUFW;
    uint4* b4 = reinterpret_cast<uint4*>(buf);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    bool buf_dirty = false;
    if (write_ac == 1 || write_ac == 3) {
        #pragma unroll
        for (int i = 0; i < 8; i++) b4[i] = zero;
    }

    while (pos < nbits && (pos < end || z != 0)) {
        u32 p = br.peek(pos);
        int len;
        if (z == 0) {
            int sym = huff(tdc[0], p, len);
            if (len == 0 || sym > 11) { atomicExch(err + img, 1); return; }
            pos += len + sym;
            if (own && dy != 0) {
                int diff = sym ? extend_bits((p << len) >> (32 - sym), sym) : 0;
                if (c < 4) dy[mcu * 4 + c] = diff;
                else if (c == 4) dcb[mcu] = diff;
                else dcr[mcu] = diff;
            }
            z = 1;
        } else {
            int rs = huff(tdc[1], p, len);
            if (len == 0) { atomicExch(err + img, 1); return; }
            int r = rs >> 4, sz = rs & 15;
            pos += len + sz;
            if (sz == 0) {
                z = (r == 15) ? (z + 16) : 64;
            } else {
                z += r;
                if (z > 63) { atomicExch(err + img, 1); return; }
                if (own) {
                    if (slot >= 0 || (write_ac == 3 && c >= 4)) {
                        buf[c_zz[z]] = (i16)extend_bits((p << len) >> (32 - sz), sz);
                        buf_dirty = true;
                    } else if ((write_ac == 2 && c >= 4) || (write_ac == 3 && c < 4)) {
                        int p64 = (int)c_zz[z];
                        int rr = p64 >> 3, cc = p64 & 7;
                        float wr = c_w2[rr], wc = c_w2[cc];
                        if (wr != 0.0f && wc != 0.0f) {
                            int val = extend_bits((p << len) >> (32 - sz), sz);
                            int q_off = (c < 4) ? 0 : ((c == 4) ? 64 : 128);
                            float dq = (float)val * qt_img[q_off + p64] * 0.125f;
                            if (rr == 0) s_eo += dq * wc;
                            else if (cc == 0) s_oe += dq * wr;
                            else s_oo += dq * wr * wc;
                        }
                    }
                }
                z++;
            }
        }
        if (z >= 64) {
            if (own) {
                if (slot >= 0) {
                    uint4* o = reinterpret_cast<uint4*>(coef + (slot * 6 + c) * 64);
                    #pragma unroll
                    for (int i = 0; i < 8; i++) o[i] = b4[i];
                } else if (write_ac == 2 && c >= 4) {
                    i16* co = coef + (c0 + mcu) * 6 + (c - 4) * 3;
                    int ieo = __float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, s_eo * 16.0f)));
                    int ioe = __float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, s_oe * 16.0f)));
                    int ioo = __float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, s_oo * 16.0f)));
                    co[0] = (i16)ieo;
                    co[1] = (i16)ioe;
                    co[2] = (i16)ioo;
                } else if (write_ac == 3) {
                    if (c < 4) {
                        if (s_eo != 0.0f || s_oe != 0.0f || s_oo != 0.0f) {
                            i16* co = coef + (c0 + mcu) * 48 + c * 3;
                            co[0] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, s_eo * 16.0f)));
                            co[1] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, s_oe * 16.0f)));
                            co[2] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, s_oo * 16.0f)));
                        }
                    } else if (buf_dirty) {
                        const float* qc = qt_img + (c == 4 ? 64 : 128);
                        float g[7][4];
                        const int rv_idx[7] = {0, 1, 2, 3, 5, 6, 7};
                        #pragma unroll 1
                        for (int k = 0; k < 7; ++k) {
                            int r = rv_idx[k];
                            int br8 = r << 3;
                            float f0 = (float)buf[br8 + 0] * qc[br8 + 0];
                            float f1 = (float)buf[br8 + 1] * qc[br8 + 1];
                            float f2 = (float)buf[br8 + 2] * qc[br8 + 2];
                            float f3 = (float)buf[br8 + 3] * qc[br8 + 3];
                            float f5 = (float)buf[br8 + 5] * qc[br8 + 5];
                            float f6 = (float)buf[br8 + 6] * qc[br8 + 6];
                            float f7 = (float)buf[br8 + 7] * qc[br8 + 7];
                            float e0 = f0 * 0.35355339f + f2 * 0.32664074f - f6 * 0.13529903f;
                            float e1 = f0 * 0.35355339f - f2 * 0.32664074f + f6 * 0.13529903f;
                            float o0 = f1 * 0.45306372f + f3 * 0.15909482f - f5 * 0.10630376f - f7 * 0.09011998f;
                            float o1 = f1 * 0.18766514f - f3 * 0.38408888f + f5 * 0.25663998f - f7 * 0.03732892f;
                            g[k][0] = e0 + o0;
                            g[k][1] = e1 + o1;
                            g[k][2] = e1 - o1;
                            g[k][3] = e0 - o0;
                        }
                        i16* co = coef + (c0 + mcu) * 48 + 16 + (c - 4) * 16;
                        #pragma unroll 1
                        for (int px = 0; px < 4; ++px) {
                            float e0 = g[0][px] * 0.35355339f + g[2][px] * 0.32664074f - g[5][px] * 0.13529903f;
                            float e1 = g[0][px] * 0.35355339f - g[2][px] * 0.32664074f + g[5][px] * 0.13529903f;
                            float o0 = g[1][px] * 0.45306372f + g[3][px] * 0.15909482f - g[4][px] * 0.10630376f - g[6][px] * 0.09011998f;
                            float o1 = g[1][px] * 0.18766514f - g[3][px] * 0.38408888f + g[4][px] * 0.25663998f - g[6][px] * 0.03732892f;
                            co[0 * 4 + px] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, (e0 + o0) * 16.0f)));
                            co[1 * 4 + px] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, (e1 + o1) * 16.0f)));
                            co[2 * 4 + px] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, (e1 - o1) * 16.0f)));
                            co[3 * 4 + px] = (i16)__float2int_rn(fminf(32767.0f, fmaxf(-32767.0f, (e0 - o0) * 16.0f)));
                        }
                    }
                }
            }
            s_eo = 0.0f; s_oe = 0.0f; s_oo = 0.0f;
            if (buf_dirty) {
                #pragma unroll
                for (int i = 0; i < 8; i++) b4[i] = zero;
                buf_dirty = false;
            }
            z = 0;
            own = true;
            if (++blk >= nblocks) { atomicExch(done + img, 1); return; }
            if (++c == 6) {
                c = 0;
                mcu++;
                slot = calc_slot(mcu);
            }
            tdc = &s_tabs[2 * blk_comp(c)];
        }
    }
}

extern "C" __global__ void k_scan_dc_batch_3comp(
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_nmcu,
    i32* __restrict__ dcd_y,
    i32* __restrict__ dcd_cb,
    i32* __restrict__ dcd_cr
) {
    int img = blockIdx.y;
    int comp = blockIdx.x;
    i64 c0 = img_dcd_c0[img];
    int nmcu = img_nmcu[img];
    i32* v = (comp == 0) ? (dcd_y + c0 * 4) : ((comp == 1) ? (dcd_cb + c0) : (dcd_cr + c0));
    int n = (comp == 0) ? (4 * nmcu) : nmcu;
    __shared__ i32 ws[32];
    int per = (n + blockDim.x - 1) / blockDim.x;
    int a = threadIdx.x * per;
    int e = min(n, a + per);
    i32 s = 0;
    for (int i = a; i < e; i++) s += v[i];
    i32 r = block_exscan<i32>(s, ws);
    for (int i = a; i < e; i++) {
        r += v[i];
        v[i] = r;
    }
}

__device__ __forceinline__ int geth(const uint4& v, int i) {
    u32 w = (i >> 1) == 0 ? v.x : (i >> 1) == 1 ? v.y : (i >> 1) == 2 ? v.z : v.w;
    return (int)(i16)(i & 1 ? w >> 16 : w & 0xffff);
}

__device__ __forceinline__ void idct_8x8_to_u8(
    const i16* __restrict__ coef_blk,
    int dc_val,
    const float* __restrict__ qt,
    u8* __restrict__ out_plane,
    int pitch,
    int ox,
    int oy
) {
    const uint4* q = reinterpret_cast<const uint4*>(coef_blk);
    float G[64];
    {
        float F[64];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint4 v = __ldg(q + k);
            #pragma unroll
            for (int i = 0; i < 8; i++) F[k * 8 + i] = (float)geth(v, i) * qt[k * 8 + i];
        }
        F[0] = (float)dc_val * qt[0];
        #pragma unroll
        for (int y = 0; y < 8; y++) {
            #pragma unroll
            for (int x = 0; x < 8; x++) {
                float s = 0.0f;
                #pragma unroll
                for (int u = 0; u < 8; u++) s += F[y * 8 + u] * c_cos[x][u];
                G[y * 8 + x] = s;
            }
        }
    }
    #pragma unroll
    for (int y = 0; y < 8; y++) {
        u8* row = out_plane + (size_t)(oy + y) * pitch + ox;
        #pragma unroll
        for (int x = 0; x < 8; x++) {
            float s = 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; v++) s += G[v * 8 + x] * c_cos[y][v];
            int px = __float2int_rn(s + 128.0f);
            if (px < 0) px = 0; else if (px > 255) px = 255;
            row[x] = (u8)px;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) k_idct_box_batch_420(
    const i16* __restrict__ coef,
    const i32* __restrict__ dcd_y,
    const i32* __restrict__ dcd_cb,
    const i32* __restrict__ dcd_cr,
    const float* __restrict__ all_qt,
    u8* __restrict__ y_planes,
    u8* __restrict__ cb_planes,
    u8* __restrict__ cr_planes,
    const i32* __restrict__ img_mcux,
    const i32* __restrict__ img_mcu_x0,
    const i32* __restrict__ img_mcu_y0,
    const i32* __restrict__ img_box_mcux,
    const i32* __restrict__ img_box_mcuy,
    const i64* __restrict__ img_coef_mcu0,
    const i64* __restrict__ img_dcd_c0,
    const i64* __restrict__ img_y_off,
    const i64* __restrict__ img_c_off
) {
    int img = blockIdx.y;
    int bmx = img_box_mcux[img];
    int bmy = img_box_mcuy[img];
    int n_box = bmx * bmy;
    int gblk = blockIdx.x * blockDim.x + threadIdx.x;
    if (gblk >= n_box * 6) return;

    int local_slot = gblk / 6;
    int c = gblk - local_slot * 6;
    int by = local_slot / bmx;
    int bx = local_slot - by * bmx;
    int mcu = (img_mcu_y0[img] + by) * img_mcux[img] + (img_mcu_x0[img] + bx);
    i64 c0 = img_dcd_c0[img];
    const i16* cblk = coef + ((img_coef_mcu0[img] + local_slot) * 6 + c) * 64;
    const float* qt = all_qt + img * 192;

    if (c < 4) {
        int cy = c >> 1, cx = c & 1;
        idct_8x8_to_u8(cblk, dcd_y[(c0 + mcu) * 4 + c], qt, y_planes + img_y_off[img], bmx * 16, bx * 16 + cx * 8, by * 16 + cy * 8);
    } else if (c == 4) {
        idct_8x8_to_u8(cblk, dcd_cb[c0 + mcu], qt + 64, cb_planes + img_c_off[img], bmx * 8, bx * 8, by * 8);
    } else {
        idct_8x8_to_u8(cblk, dcd_cr[c0 + mcu], qt + 128, cr_planes + img_c_off[img], bmx * 8, bx * 8, by * 8);
    }
}

extern "C" __global__ void k_ycbcr_to_rgb_batch_fancy(
    const u8* __restrict__ y_planes,
    const u8* __restrict__ cb_planes,
    const u8* __restrict__ cr_planes,
    u8* __restrict__ out_rgbs,
    const i64* __restrict__ img_y_off,
    const i64* __restrict__ img_c_off,
    const i64* __restrict__ img_rgb_off,
    const i32* __restrict__ img_box_mcux,
    const i32* __restrict__ img_box_mcuy,
    const i32* __restrict__ img_mcu_x0,
    const i32* __restrict__ img_mcu_y0,
    const i32* __restrict__ img_rx0,
    const i32* __restrict__ img_ry0,
    const i32* __restrict__ img_rw,
    const i32* __restrict__ img_rh,
    const i32* __restrict__ img_W,
    const i32* __restrict__ img_H
) {
    int img = blockIdx.z;
    int rw = img_rw[img];
    int rh = img_rh[img];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rw || y >= rh) return;

    int mx0 = img_mcu_x0[img], my0 = img_mcu_y0[img];
    int box_y_w = img_box_mcux[img] * 16;
    int box_c_w = img_box_mcux[img] * 8;
    int box_c_h = img_box_mcuy[img] * 8;
    int full_c_w = (img_W[img] + 1) >> 1;
    int full_c_h = (img_H[img] + 1) >> 1;

    int lx = (img_rx0[img] - mx0 * 16) + x;
    int ly = (img_ry0[img] - my0 * 16) + y;

    const u8* yp = y_planes + img_y_off[img];
    const u8* cbp = cb_planes + img_c_off[img];
    const u8* crp = cr_planes + img_c_off[img];

    int Y = (int)yp[(size_t)ly * box_y_w + lx];
    int gx = mx0 * 16 + lx;
    int gy = my0 * 16 + ly;
    int gcx = gx >> 1;
    int gcy = gy >> 1;
    int gcx_n = (gx & 1) ? min(full_c_w - 1, gcx + 1) : max(0, gcx - 1);
    int gcy_n = (gy & 1) ? min(full_c_h - 1, gcy + 1) : max(0, gcy - 1);

    int lcx = gcx - mx0 * 8;
    int lcy = gcy - my0 * 8;
    int lcx_n = min(box_c_w - 1, max(0, gcx_n - mx0 * 8));
    int lcy_n = min(box_c_h - 1, max(0, gcy_n - my0 * 8));

    int cb = (9 * cbp[(size_t)lcy * box_c_w + lcx] + 3 * cbp[(size_t)lcy * box_c_w + lcx_n]
            + 3 * cbp[(size_t)lcy_n * box_c_w + lcx] + cbp[(size_t)lcy_n * box_c_w + lcx_n] + 8) >> 4;
    int cr = (9 * crp[(size_t)lcy * box_c_w + lcx] + 3 * crp[(size_t)lcy * box_c_w + lcx_n]
            + 3 * crp[(size_t)lcy_n * box_c_w + lcx] + crp[(size_t)lcy_n * box_c_w + lcx_n] + 8) >> 4;

    float fcb = (float)(cb - 128);
    float fcr = (float)(cr - 128);
    int R = __float2int_rn((float)Y + 1.40200f * fcr);
    int G = __float2int_rn((float)Y - 0.344136286f * fcb - 0.714136286f * fcr);
    int B = __float2int_rn((float)Y + 1.77200f * fcb);
    if (R < 0) R = 0; else if (R > 255) R = 255;
    if (G < 0) G = 0; else if (G > 255) G = 255;
    if (B < 0) B = 0; else if (B > 255) B = 255;

    u8* dst = out_rgbs + img_rgb_off[img] + ((size_t)y * rw + x) * 3;
    dst[0] = (u8)R;
    dst[1] = (u8)G;
    dst[2] = (u8)B;
}

extern "C" __global__ void k_mark_roi_mcus(
    const i32* __restrict__ roi_img,
    const i32* __restrict__ roi_mx0,
    const i32* __restrict__ roi_my0,
    const i32* __restrict__ roi_bmx,
    const i32* __restrict__ roi_bmy,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_mcux,
    i32* __restrict__ mcu_mask
) {
    int r = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int bmx = roi_bmx[r];
    int bmy = roi_bmy[r];
    if (idx >= bmx * bmy) return;
    int img = roi_img[r];
    int by = idx / bmx;
    int bx = idx - by * bmx;
    int my = roi_my0[r] + by;
    int mx = roi_mx0[r] + bx;
    mcu_mask[img_dcd_c0[img] + (i64)my * img_mcux[img] + mx] = 1;
}

extern "C" __global__ void k_invert_mcu_slots(
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_nmcu,
    const i32* __restrict__ mcu_slot,
    i32* __restrict__ slot_img,
    i32* __restrict__ slot_mcu
) {
    int img = blockIdx.y;
    int mcu = blockIdx.x * blockDim.x + threadIdx.x;
    if (mcu >= img_nmcu[img]) return;
    int s = mcu_slot[img_dcd_c0[img] + mcu];
    if (s >= 0) {
        slot_img[s] = img;
        slot_mcu[s] = mcu;
    }
}

extern "C" __global__ void __launch_bounds__(256) k_decode_batch_420_slots(
    const u8* __restrict__ dst_buf,
    const i64* __restrict__ img_word_off,
    const u32* __restrict__ img_nbits,
    const Tab* __restrict__ all_tabs,
    const i32* __restrict__ blk_img,
    const i32* __restrict__ blk_sub,
    const i32* __restrict__ img_sub0,
    const i32* __restrict__ img_nsub,
    const i64* __restrict__ img_nblocks,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ mcu_slot,
    const St* __restrict__ ent,
    const i64* __restrict__ base,
    i16* __restrict__ coef,
    i32* __restrict__ dcd_y,
    i32* __restrict__ dcd_cb,
    i32* __restrict__ dcd_cr,
    i32* __restrict__ err,
    i32* __restrict__ done
) {
    __shared__ Tab s_tabs[6];
    __shared__ i16 s_buf[TPB * BUFW];
    int img = blk_img[blockIdx.x];
    load_tabs(all_tabs + img * 6, s_tabs);
    __syncthreads();

    if (err[img] != 0) return;
    int j = blk_sub[blockIdx.x] + threadIdx.x;
    if (j >= img_nsub[img]) return;
    int g = img_sub0[img] + j;
    i64 nblocks = img_nblocks[img];
    i64 blk = base[g];
    if (blk >= nblocks) return;

    u32 nbits = img_nbits[img];
    St s = ent[g];
    u32 end = (u32)(j + 1) * SEG_BITS;
    if (end > nbits) end = nbits;

    i64 c0 = img_dcd_c0[img];
    i32* dy = dcd_y ? (dcd_y + c0 * 4) : 0;
    i32* dcb = dcd_cb ? (dcd_cb + c0) : 0;
    i32* dcr = dcd_cr ? (dcd_cr + c0) : 0;
    const i32* mslot = mcu_slot + c0;

    BR br;
    br.w = reinterpret_cast<const u32*>(dst_buf + img_word_off[img]);
    br.seek(s.pos);
    u32 pos = s.pos;
    int c = s.c, z = s.z;
    bool own = (z == 0);
    const Tab* tdc = &s_tabs[2 * blk_comp(c)];
    int mcu = (int)(blk / 6);
    i64 slot = (i64)mslot[mcu];

    i16* buf = s_buf + threadIdx.x * BUFW;
    uint4* b4 = reinterpret_cast<uint4*>(buf);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    if (own && slot >= 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) b4[i] = zero;
    }

    while (pos < nbits && (pos < end || z != 0)) {
        u32 p = br.peek(pos);
        int len;
        if (z == 0) {
            int sym = huff(tdc[0], p, len);
            if (len == 0 || sym > 11) { atomicExch(err + img, 1); return; }
            pos += len + sym;
            if (own && dy != 0) {
                int diff = sym ? extend_bits((p << len) >> (32 - sym), sym) : 0;
                if (c < 4) dy[mcu * 4 + c] = diff;
                else if (c == 4) dcb[mcu] = diff;
                else dcr[mcu] = diff;
            }
            z = 1;
        } else {
            int rs = huff(tdc[1], p, len);
            if (len == 0) { atomicExch(err + img, 1); return; }
            int r = rs >> 4, sz = rs & 15;
            pos += len + sz;
            if (sz == 0) {
                z = (r == 15) ? (z + 16) : 64;
            } else {
                z += r;
                if (z > 63) { atomicExch(err + img, 1); return; }
                if (own && slot >= 0) {
                    buf[c_zz[z]] = (i16)extend_bits((p << len) >> (32 - sz), sz);
                }
                z++;
            }
        }
        if (z >= 64) {
            if (own && slot >= 0) {
                uint4* o = reinterpret_cast<uint4*>(coef + (slot * 6 + c) * 64);
                #pragma unroll
                for (int i = 0; i < 8; i++) o[i] = b4[i];
            }
            z = 0;
            own = true;
            if (++blk >= nblocks) { atomicExch(done + img, 1); return; }
            if (++c == 6) {
                c = 0;
                mcu++;
                slot = (i64)mslot[mcu];
            }
            tdc = &s_tabs[2 * blk_comp(c)];
            if (slot >= 0) {
                #pragma unroll
                for (int i = 0; i < 8; i++) b4[i] = zero;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) k_idct_slots_420(
    const i16* __restrict__ coef,
    const i32* __restrict__ dcd_y,
    const i32* __restrict__ dcd_cb,
    const i32* __restrict__ dcd_cr,
    const float* __restrict__ all_qt,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ slot_img,
    const i32* __restrict__ slot_mcu,
    int tot_slots,
    u8* __restrict__ y_slots,
    u8* __restrict__ cb_slots,
    u8* __restrict__ cr_slots
) {
    int gblk = blockIdx.x * blockDim.x + threadIdx.x;
    if (gblk >= tot_slots * 6) return;
    int slot = gblk / 6;
    int c = gblk - slot * 6;
    int img = slot_img[slot];
    int mcu = slot_mcu[slot];
    i64 c0 = img_dcd_c0[img];
    const i16* cblk = coef + ((i64)slot * 6 + c) * 64;
    const float* qt = all_qt + img * 192;

    if (c < 4) {
        int cy = c >> 1, cx = c & 1;
        idct_8x8_to_u8(cblk, dcd_y[(c0 + mcu) * 4 + c], qt, y_slots + (size_t)slot * 256, 16, cx * 8, cy * 8);
    } else if (c == 4) {
        idct_8x8_to_u8(cblk, dcd_cb[c0 + mcu], qt + 64, cb_slots + (size_t)slot * 64, 8, 0, 0);
    } else {
        idct_8x8_to_u8(cblk, dcd_cr[c0 + mcu], qt + 128, cr_slots + (size_t)slot * 64, 8, 0, 0);
    }
}

extern "C" __global__ void k_ycbcr_to_rgb_multi_roi(
    const u8* __restrict__ y_slots,
    const u8* __restrict__ cb_slots,
    const u8* __restrict__ cr_slots,
    const i32* __restrict__ mcu_slot,
    u8* __restrict__ out_rgbs,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_mcux,
    const i32* __restrict__ img_W,
    const i32* __restrict__ img_H,
    const i32* __restrict__ roi_img,
    const i32* __restrict__ roi_rx0,
    const i32* __restrict__ roi_ry0,
    const i32* __restrict__ roi_rw,
    const i32* __restrict__ roi_rh,
    const i64* __restrict__ roi_rgb_off
) {
    int r = blockIdx.z;
    int rw = roi_rw[r];
    int rh = roi_rh[r];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rw || y >= rh) return;

    int img = roi_img[r];
    i64 c0 = img_dcd_c0[img];
    int mcux = img_mcux[img];
    int full_c_w = (img_W[img] + 1) >> 1;
    int full_c_h = (img_H[img] + 1) >> 1;

    int gx = roi_rx0[r] + x;
    int gy = roi_ry0[r] + y;
    int mx = gx >> 4;
    int my = gy >> 4;
    int s00 = mcu_slot[c0 + (i64)my * mcux + mx];
    int Y = (int)y_slots[(size_t)s00 * 256 + ((gy & 15) << 4) + (gx & 15)];

    int gcx = gx >> 1;
    int gcy = gy >> 1;
    int gcx_n = (gx & 1) ? min(full_c_w - 1, gcx + 1) : max(0, gcx - 1);
    int gcy_n = (gy & 1) ? min(full_c_h - 1, gcy + 1) : max(0, gcy - 1);

    int mx_n = gcx_n >> 3;
    int my_n = gcy_n >> 3;
    int s01 = (mx_n == mx) ? s00 : mcu_slot[c0 + (i64)my * mcux + mx_n];
    int s10 = (my_n == my) ? s00 : mcu_slot[c0 + (i64)my_n * mcux + mx];
    int s11 = (mx_n == mx && my_n == my) ? s00 : ((my_n == my) ? s01 : ((mx_n == mx) ? s10 : mcu_slot[c0 + (i64)my_n * mcux + mx_n]));

    int lx = gcx & 7, ly = gcy & 7;
    int lx_n = gcx_n & 7, ly_n = gcy_n & 7;
    size_t o00 = (size_t)s00 * 64 + (ly << 3) + lx;
    size_t o01 = (size_t)s01 * 64 + (ly << 3) + lx_n;
    size_t o10 = (size_t)s10 * 64 + (ly_n << 3) + lx;
    size_t o11 = (size_t)s11 * 64 + (ly_n << 3) + lx_n;

    int cb = (9 * cb_slots[o00] + 3 * cb_slots[o01] + 3 * cb_slots[o10] + cb_slots[o11] + 8) >> 4;
    int cr = (9 * cr_slots[o00] + 3 * cr_slots[o01] + 3 * cr_slots[o10] + cr_slots[o11] + 8) >> 4;

    float fcb = (float)(cb - 128);
    float fcr = (float)(cr - 128);
    int R = __float2int_rn((float)Y + 1.40200f * fcr);
    int G = __float2int_rn((float)Y - 0.344136286f * fcb - 0.714136286f * fcr);
    int B = __float2int_rn((float)Y + 1.77200f * fcb);
    if (R < 0) R = 0; else if (R > 255) R = 255;
    if (G < 0) G = 0; else if (G > 255) G = 255;
    if (B < 0) B = 0; else if (B > 255) B = 255;

    u8* dst = out_rgbs + roi_rgb_off[r] + ((size_t)y * rw + x) * 3;
    dst[0] = (u8)R;
    dst[1] = (u8)G;
    dst[2] = (u8)B;
}

extern "C" __global__ void k_dc_to_rgb8_batch_420(
    const i32* __restrict__ dcd_y,
    const i32* __restrict__ dcd_cb,
    const i32* __restrict__ dcd_cr,
    const i16* __restrict__ chroma_ac,
    const float* __restrict__ all_qt,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_mcux,
    const i32* __restrict__ img_w8,
    const i32* __restrict__ img_h8,
    const i64* __restrict__ img_rgb_off,
    u8* __restrict__ out_rgb8
) {
    int img = blockIdx.z;
    int w8 = img_w8[img];
    int h8 = img_h8[img];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w8 || y >= h8) return;

    int mx = x >> 1, my = y >> 1;
    int mcu = my * img_mcux[img] + mx;
    i64 c0 = img_dcd_c0[img];
    int c = ((y & 1) << 1) | (x & 1);
    const float* qt = all_qt + img * 192;
    float Y = (float)dcd_y[(c0 + mcu) * 4 + c] * qt[0] * 0.125f + 128.0f;
    float sx = (x & 1) ? -1.0f : 1.0f;
    float sy = (y & 1) ? -1.0f : 1.0f;
    const i16* ac = chroma_ac + (c0 + mcu) * 6;
    float cb_dc = (float)dcd_cb[c0 + mcu] * qt[64] * 0.125f;
    float cr_dc = (float)dcd_cr[c0 + mcu] * qt[128] * 0.125f;
    float Cb = cb_dc + (sx * (float)ac[0] + sy * (float)ac[1] + (sx * sy) * (float)ac[2]) * 0.0625f;
    float Cr = cr_dc + (sx * (float)ac[3] + sy * (float)ac[4] + (sx * sy) * (float)ac[5]) * 0.0625f;
    if (Y < 0.0f) Y = 0.0f; else if (Y > 255.0f) Y = 255.0f;
    if (Cb < -128.0f) Cb = -128.0f; else if (Cb > 127.0f) Cb = 127.0f;
    if (Cr < -128.0f) Cr = -128.0f; else if (Cr > 127.0f) Cr = 127.0f;
    int R = __float2int_rn(Y + 1.40200f * Cr);
    int G = __float2int_rn(Y - 0.344136286f * Cb - 0.714136286f * Cr);
    int B = __float2int_rn(Y + 1.77200f * Cb);
    if (R < 0) R = 0; else if (R > 255) R = 255;
    if (G < 0) G = 0; else if (G > 255) G = 255;
    if (B < 0) B = 0; else if (B > 255) B = 255;

    u8* dst = out_rgb8 + img_rgb_off[img] + ((size_t)y * w8 + x) * 3;
    dst[0] = (u8)R;
    dst[1] = (u8)G;
    dst[2] = (u8)B;
}

extern "C" __global__ void k_dc_to_rgb4_batch_420(
    const i32* __restrict__ dcd_y,
    const i32* __restrict__ dcd_cb,
    const i32* __restrict__ dcd_cr,
    const i16* __restrict__ ac4,
    const float* __restrict__ all_qt,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_mcux,
    const i32* __restrict__ img_w4,
    const i32* __restrict__ img_h4,
    const i64* __restrict__ img_rgb_off,
    u8* __restrict__ out_rgb4
) {
    int img = blockIdx.z;
    int w4 = img_w4[img];
    int h4 = img_h4[img];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w4 || y >= h4) return;

    int mx = x >> 2, my = y >> 2;
    int mcu = my * img_mcux[img] + mx;
    i64 c0 = img_dcd_c0[img];
    int c = (((y >> 1) & 1) << 1) | ((x >> 1) & 1);
    const float* qt = all_qt + img * 192;
    const i16* ac = ac4 + (c0 + mcu) * 48;
    const i16* y_ac = ac + c * 3;
    float sx = (x & 1) ? -1.0f : 1.0f;
    float sy = (y & 1) ? -1.0f : 1.0f;
    float Y = (float)dcd_y[(c0 + mcu) * 4 + c] * qt[0] * 0.125f + 128.0f
            + (sx * (float)y_ac[0] + sy * (float)y_ac[1] + (sx * sy) * (float)y_ac[2]) * 0.0625f;
    int ci = ((y & 3) << 2) | (x & 3);
    float Cb = (float)dcd_cb[c0 + mcu] * qt[64] * 0.125f + (float)ac[16 + ci] * 0.0625f;
    float Cr = (float)dcd_cr[c0 + mcu] * qt[128] * 0.125f + (float)ac[32 + ci] * 0.0625f;
    if (Y < 0.0f) Y = 0.0f; else if (Y > 255.0f) Y = 255.0f;
    if (Cb < -128.0f) Cb = -128.0f; else if (Cb > 127.0f) Cb = 127.0f;
    if (Cr < -128.0f) Cr = -128.0f; else if (Cr > 127.0f) Cr = 127.0f;
    int R = __float2int_rn(Y + 1.40200f * Cr);
    int G = __float2int_rn(Y - 0.344136286f * Cb - 0.714136286f * Cr);
    int B = __float2int_rn(Y + 1.77200f * Cb);
    if (R < 0) R = 0; else if (R > 255) R = 255;
    if (G < 0) G = 0; else if (G > 255) G = 255;
    if (B < 0) B = 0; else if (B > 255) B = 255;

    u8* dst = out_rgb4 + img_rgb_off[img] + ((size_t)y * w4 + x) * 3;
    dst[0] = (u8)R;
    dst[1] = (u8)G;
    dst[2] = (u8)B;
}
"""

_KERNEL_NAMES = (
    "k_unstuff_count_chunks",
    "k_unstuff_prefix_imgs",
    "k_unstuff_scatter_chunks",
    "k_init_batch_420",
    "k_sync_batch_420",
    "k_link_batch_420",
    "k_scan_cnt_batch_420",
    "k_decode_batch_420",
    "k_decode_batch_420_slots",
    "k_scan_dc_batch_3comp",
    "k_mark_roi_mcus",
    "k_invert_mcu_slots",
    "k_idct_box_batch_420",
    "k_idct_slots_420",
    "k_ycbcr_to_rgb_batch_fancy",
    "k_ycbcr_to_rgb_multi_roi",
    "k_dc_to_rgb8_batch_420",
    "k_dc_to_rgb4_batch_420",
)


def get_gjpeg_kernels(device: torch.device) -> dict[str, ctypes.c_void_p] | None:
    try:
        return compile_kernels("gjpeg_batch_420_v5", _GJPEG_BATCH_CUDA_SRC, _KERNEL_NAMES, device)
    except Exception:
        return None


def _gpu_unstuff_batch(
    kernels: dict[str, ctypes.c_void_p],
    d_raw: torch.Tensor,
    d_dst: torch.Tensor,
    raw_offs: np.ndarray,
    raw_lens: np.ndarray,
    dst_offs: np.ndarray,
    d_raw_offs: torch.Tensor,
    d_raw_lens: torch.Tensor,
    d_dst_offs: torch.Tensor,
    d_out_nbytes: torch.Tensor,
    d_err: torch.Tensor,
    device: torch.device,
) -> None:
    """3-pass multi-block 8KB coalesced FF00->FF unstuffing across entire batch."""
    n_b = len(raw_lens)
    uchunk = 8192
    nchunks_np = ((raw_lens.astype(np.int64) + uchunk - 1) // uchunk).astype(np.int32)
    chunk0_np = np.zeros(n_b, dtype=np.int32)
    if n_b > 1:
        np.cumsum(nchunks_np[:-1], out=chunk0_np[1:])
    tot_chunks = int(chunk0_np[-1] + nchunks_np[-1]) if n_b > 0 else 0
    if tot_chunks <= 0:
        return
    chunk_img_np = np.repeat(np.arange(n_b, dtype=np.int32), nchunks_np)
    chunk_local_np = np.arange(tot_chunks, dtype=np.int32) - np.repeat(chunk0_np, nchunks_np)

    d_chunk0 = torch.from_numpy(chunk0_np).to(device, non_blocking=True)
    d_nchunks = torch.from_numpy(nchunks_np).to(device, non_blocking=True)
    d_chunk_img = torch.from_numpy(chunk_img_np).to(device, non_blocking=True)
    d_chunk_local = torch.from_numpy(chunk_local_np).to(device, non_blocking=True)
    d_chunk_keep = torch.empty((tot_chunks,), device=device, dtype=torch.int32)
    d_chunk_stop = torch.empty((tot_chunks,), device=device, dtype=torch.int32)
    d_chunk_out_off = torch.empty((tot_chunks,), device=device, dtype=torch.int32)
    d_img_ecs_end = torch.empty((n_b,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_unstuff_count_chunks"],
        (tot_chunks, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_raw.data_ptr()),
            ctypes.c_void_p(d_raw_offs.data_ptr()),
            ctypes.c_void_p(d_raw_lens.data_ptr()),
            ctypes.c_void_p(d_chunk_img.data_ptr()),
            ctypes.c_void_p(d_chunk_local.data_ptr()),
            ctypes.c_void_p(d_chunk_keep.data_ptr()),
            ctypes.c_void_p(d_chunk_stop.data_ptr()),
        ),
        device,
    )
    launch_kernel(
        kernels["k_unstuff_prefix_imgs"],
        (n_b, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_raw.data_ptr()),
            ctypes.c_void_p(d_dst.data_ptr()),
            ctypes.c_void_p(d_raw_offs.data_ptr()),
            ctypes.c_void_p(d_raw_lens.data_ptr()),
            ctypes.c_void_p(d_dst_offs.data_ptr()),
            ctypes.c_void_p(d_chunk0.data_ptr()),
            ctypes.c_void_p(d_nchunks.data_ptr()),
            ctypes.c_void_p(d_chunk_keep.data_ptr()),
            ctypes.c_void_p(d_chunk_stop.data_ptr()),
            ctypes.c_void_p(d_chunk_out_off.data_ptr()),
            ctypes.c_void_p(d_img_ecs_end.data_ptr()),
            ctypes.c_void_p(d_out_nbytes.data_ptr()),
            ctypes.c_void_p(d_err.data_ptr()),
        ),
        device,
    )
    launch_kernel(
        kernels["k_unstuff_scatter_chunks"],
        (tot_chunks, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_raw.data_ptr()),
            ctypes.c_void_p(d_dst.data_ptr()),
            ctypes.c_void_p(d_raw_offs.data_ptr()),
            ctypes.c_void_p(d_raw_lens.data_ptr()),
            ctypes.c_void_p(d_dst_offs.data_ptr()),
            ctypes.c_void_p(d_img_ecs_end.data_ptr()),
            ctypes.c_void_p(d_chunk_img.data_ptr()),
            ctypes.c_void_p(d_chunk_local.data_ptr()),
            ctypes.c_void_p(d_chunk_out_off.data_ptr()),
            ctypes.c_void_p(d_err.data_ptr()),
        ),
        device,
    )


@dataclass
class GpuMultiRoiBatch:
    """GPU-resident decoded RGB ROI batch (zero D2H until caller requests it!)."""
    d_out_rgbs: torch.Tensor
    d_roi_rgb_off: torch.Tensor
    d_roi_rw: torch.Tensor
    d_roi_rh: torch.Tensor
    roi_rgb_off_np: np.ndarray
    roi_rx0_np: np.ndarray
    roi_ry0_np: np.ndarray
    roi_rw_np: np.ndarray
    roi_rh_np: np.ndarray
    roi_ok_np: np.ndarray
    img_ok_by_orig: dict[int, bool]
    roi_slices_by_orig: dict[int, list[int]]


def merge_gpu_multi_roi_batches(
    entries: Sequence[tuple[list[int], GpuMultiRoiBatch, list[tuple]]],
    device: torch.device,
) -> tuple[list[int], GpuMultiRoiBatch, list[tuple]]:
    """Merge multiple GpuMultiRoiBatch wave fragments into a single VRAM batch to maximize GPU occupancy."""
    if len(entries) == 1:
        return entries[0]
    merged_js: list[int] = []
    merged_peaks: list[tuple] = []
    rgb_tensors: list[torch.Tensor] = []
    off_parts: list[np.ndarray] = []
    rx0_parts: list[np.ndarray] = []
    ry0_parts: list[np.ndarray] = []
    rw_parts: list[np.ndarray] = []
    rh_parts: list[np.ndarray] = []
    ok_parts: list[np.ndarray] = []
    img_ok_by_orig: dict[int, bool] = {}
    roi_slices_by_orig: dict[int, list[int]] = {}
    byte_off = 0
    rid_off = 0
    ci_off = 0
    for sub_js, mb, sub_peaks in entries:
        n_sub = len(sub_js)
        n_rois_sub = int(len(mb.roi_rw_np))
        merged_js.extend(sub_js)
        rgb_tensors.append(mb.d_out_rgbs)
        if n_rois_sub > 0:
            off_parts.append(mb.roi_rgb_off_np + byte_off)
            rx0_parts.append(mb.roi_rx0_np)
            ry0_parts.append(mb.roi_ry0_np)
            rw_parts.append(mb.roi_rw_np)
            rh_parts.append(mb.roi_rh_np)
            ok_parts.append(mb.roi_ok_np)
        for ci, ok in mb.img_ok_by_orig.items():
            img_ok_by_orig[ci + ci_off] = ok
        for ci, rids in mb.roi_slices_by_orig.items():
            roi_slices_by_orig[ci + ci_off] = [r + rid_off for r in rids]
        for pk in sub_peaks:
            merged_peaks.append((pk[0] + ci_off, pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8]))
        byte_off += int(mb.d_out_rgbs.numel())
        rid_off += n_rois_sub
        ci_off += n_sub

    d_out_rgbs = torch.cat(rgb_tensors, dim=0)
    if off_parts:
        roi_rgb_off_np = np.concatenate(off_parts, axis=0)
        roi_rx0_np = np.concatenate(rx0_parts, axis=0)
        roi_ry0_np = np.concatenate(ry0_parts, axis=0)
        roi_rw_np = np.concatenate(rw_parts, axis=0)
        roi_rh_np = np.concatenate(rh_parts, axis=0)
        roi_ok_np = np.concatenate(ok_parts, axis=0)
    else:
        roi_rgb_off_np = np.zeros((0,), dtype=np.int64)
        roi_rx0_np = np.zeros((0,), dtype=np.int32)
        roi_ry0_np = np.zeros((0,), dtype=np.int32)
        roi_rw_np = np.zeros((0,), dtype=np.int32)
        roi_rh_np = np.zeros((0,), dtype=np.int32)
        roi_ok_np = np.zeros((0,), dtype=bool)
    merged_mb = GpuMultiRoiBatch(
        d_out_rgbs=d_out_rgbs,
        d_roi_rgb_off=torch.from_numpy(roi_rgb_off_np).to(device, non_blocking=True),
        d_roi_rw=torch.from_numpy(roi_rw_np).to(device, non_blocking=True),
        d_roi_rh=torch.from_numpy(roi_rh_np).to(device, non_blocking=True),
        roi_rgb_off_np=roi_rgb_off_np,
        roi_rx0_np=roi_rx0_np,
        roi_ry0_np=roi_ry0_np,
        roi_rw_np=roi_rw_np,
        roi_rh_np=roi_rh_np,
        roi_ok_np=roi_ok_np,
        img_ok_by_orig=img_ok_by_orig,
        roi_slices_by_orig=roi_slices_by_orig,
    )
    return merged_js, merged_mb, merged_peaks


def _pack_raw_to_gpu(
    raw_items: Sequence[bytes | None],
    valid_idx: Sequence[int],
    hdrs: Sequence[JpegHeader420],
    raw_offs: np.ndarray,
    raw_lens: np.ndarray,
    tot_raw: int,
    device: torch.device,
    pin_holder: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Pack compressed JPEG ECS payloads and transfer to GPU with minimal CPU/DMA overhead."""
    high_vram = is_high_vram(device)
    pin_cap = (512 * 1024 * 1024) if high_vram else (384 * 1024 * 1024)
    pin_min = (256 * 1024 * 1024) if high_vram else (192 * 1024 * 1024)
    if os.name != "nt" and pin_holder is not None and tot_raw <= pin_cap:
        pin = pin_holder[0]
        if pin is None or int(pin.numel()) < tot_raw:
            alloc_sz = max(tot_raw, pin_min)
            pin = torch.empty(alloc_sz, dtype=torch.uint8, pin_memory=True)
            pin_holder[0] = pin
        h_np = pin.numpy()
        for i, (idx, hdr) in enumerate(zip(valid_idx, hdrs)):
            raw = raw_items[idx]
            assert raw is not None
            o = int(raw_offs[i])
            l = int(raw_lens[i])
            h_np[o : o + l] = np.frombuffer(raw, dtype=np.uint8, count=l, offset=hdr.ecs_offset)
        return pin[:tot_raw].to(device, non_blocking=True)

    ba = bytearray(tot_raw)
    mv = memoryview(ba)
    for i, (idx, hdr) in enumerate(zip(valid_idx, hdrs)):
        raw = raw_items[idx]
        assert raw is not None
        o = int(raw_offs[i])
        l = int(raw_lens[i])
        mv[o : o + l] = memoryview(raw)[hdr.ecs_offset : hdr.ecs_offset + l]
    del mv
    return torch.from_numpy(np.frombuffer(ba, dtype=np.uint8)).to(device, non_blocking=True)


def build_gpu_multi_roi_from_rgbs(
    rgb_items: Sequence[np.ndarray | None],
    roi_lists: Sequence[Sequence[tuple[int, int, int, int] | None]],
    device: torch.device,
) -> GpuMultiRoiBatch | None:
    """Pack CPU-decoded RGB image ROIs (e.g., PNGs / non-4:2:0 JPEGs) into a GpuMultiRoiBatch."""
    if not rgb_items or device.type != "cuda":
        return None
    roi_rx0_l: list[int] = []
    roi_ry0_l: list[int] = []
    roi_rw_l: list[int] = []
    roi_rh_l: list[int] = []
    roi_rgb_off_l: list[int] = []
    roi_slices_by_orig: dict[int, list[int]] = {}
    img_ok_by_orig: dict[int, bool] = {}
    crops: list[np.ndarray] = []
    tot_rgb = 0

    for idx, (rgb, rlist) in enumerate(zip(rgb_items, roi_lists)):
        if rgb is None or rgb.size == 0 or not rlist:
            img_ok_by_orig[idx] = False
            continue
        H, W = int(rgb.shape[0]), int(rgb.shape[1])
        cur_rids: list[int] = []
        for roi in rlist:
            if roi is None:
                rx0, ry0, rx1, ry1 = 0, 0, W, H
            else:
                rx0 = max(0, min(W, int(roi[0])))
                ry0 = max(0, min(H, int(roi[1])))
                rx1 = max(rx0, min(W, int(roi[2])))
                ry1 = max(ry0, min(H, int(roi[3])))
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
            rw, rh = rx1 - rx0, ry1 - ry0
            crop = np.ascontiguousarray(rgb[ry0:ry1, rx0:rx1, :3], dtype=np.uint8)
            rid = len(roi_rx0_l)
            cur_rids.append(rid)
            roi_rx0_l.append(rx0)
            roi_ry0_l.append(ry0)
            roi_rw_l.append(rw)
            roi_rh_l.append(rh)
            roi_rgb_off_l.append(tot_rgb)
            crops.append(crop)
            tot_rgb += ((rw * rh * 3 + 15) // 16) * 16
        if cur_rids:
            img_ok_by_orig[idx] = True
            roi_slices_by_orig[idx] = cur_rids
        else:
            img_ok_by_orig[idx] = False

    if not crops:
        return None
    h_buf = np.zeros(tot_rgb, dtype=np.uint8)
    for off, crop in zip(roi_rgb_off_l, crops):
        flat = crop.reshape(-1)
        h_buf[off : off + flat.size] = flat
    d_out_rgbs = torch.from_numpy(h_buf).to(device, non_blocking=True)
    roi_rgb_off_np = np.asarray(roi_rgb_off_l, dtype=np.int64)
    roi_rx0_np = np.asarray(roi_rx0_l, dtype=np.int32)
    roi_ry0_np = np.asarray(roi_ry0_l, dtype=np.int32)
    roi_rw_np = np.asarray(roi_rw_l, dtype=np.int32)
    roi_rh_np = np.asarray(roi_rh_l, dtype=np.int32)
    return GpuMultiRoiBatch(
        d_out_rgbs=d_out_rgbs,
        d_roi_rgb_off=torch.from_numpy(roi_rgb_off_np).to(device, non_blocking=True),
        d_roi_rw=torch.from_numpy(roi_rw_np).to(device, non_blocking=True),
        d_roi_rh=torch.from_numpy(roi_rh_np).to(device, non_blocking=True),
        roi_rgb_off_np=roi_rgb_off_np,
        roi_rx0_np=roi_rx0_np,
        roi_ry0_np=roi_ry0_np,
        roi_rw_np=roi_rw_np,
        roi_rh_np=roi_rh_np,
        roi_ok_np=np.ones((len(crops),), dtype=bool),
        img_ok_by_orig=img_ok_by_orig,
        roi_slices_by_orig=roi_slices_by_orig,
    )


def decode_batch_420_gpu_multi_rois(
    raw_items: Sequence[bytes | None],
    roi_lists: Sequence[Sequence[tuple[int, int, int, int] | None]],
    device: torch.device,
    hdr_cache: dict[int, JpegHeader420 | None] | None = None,
    cache_keys: Sequence[int] | None = None,
    pin_holder: list[torch.Tensor | None] | None = None,
) -> GpuMultiRoiBatch | None:
    """Batch-decode baseline 4:2:0 JPEGs on GPU, reconstructing MULTIPLE disjoint ROIs per image
    with ZERO duplicate MCU decoding and keeping RGB ROIs resident on GPU!"""
    n_in = len(raw_items)
    if n_in == 0 or device.type != "cuda":
        return None
    kernels = get_gjpeg_kernels(device)
    if kernels is None:
        return None

    valid_idx: list[int] = []
    hdrs: list[JpegHeader420] = []
    roi_img_l: list[int] = []
    roi_rx0_l: list[int] = []
    roi_ry0_l: list[int] = []
    roi_rw_l: list[int] = []
    roi_rh_l: list[int] = []
    roi_mx0_l: list[int] = []
    roi_my0_l: list[int] = []
    roi_bmx_l: list[int] = []
    roi_bmy_l: list[int] = []
    roi_rgb_off_l: list[int] = []
    roi_slices_by_orig: dict[int, list[int]] = {}
    tot_rgb = 0

    for idx, (raw, rlist) in enumerate(zip(raw_items, roi_lists)):
        if not raw or not rlist:
            continue
        if hdr_cache is not None and cache_keys is not None:
            ck = cache_keys[idx]
            if ck in hdr_cache:
                hdr = hdr_cache[ck]
            else:
                hdr = parse_jpeg_420(raw)
                hdr_cache[ck] = hdr
        else:
            hdr = parse_jpeg_420(raw)
        if hdr is None or len(raw) <= hdr.ecs_offset:
            continue
        W, H = hdr.width, hdr.height
        img_i = len(valid_idx)
        cur_rids: list[int] = []
        for roi in rlist:
            if roi is None:
                rx0, ry0, rx1, ry1 = 0, 0, W, H
            else:
                rx0 = max(0, min(W, int(roi[0])))
                ry0 = max(0, min(H, int(roi[1])))
                rx1 = max(rx0, min(W, int(roi[2])))
                ry1 = max(ry0, min(H, int(roi[3])))
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
            mx0 = max(0, (rx0 // 16) - 1)
            my0 = max(0, (ry0 // 16) - 1)
            mx1 = min(hdr.mcux, ((rx1 + 15) // 16) + 1)
            my1 = min(hdr.mcuy, ((ry1 + 15) // 16) + 1)
            rw, rh = rx1 - rx0, ry1 - ry0
            rid = len(roi_img_l)
            cur_rids.append(rid)
            roi_img_l.append(img_i)
            roi_rx0_l.append(rx0)
            roi_ry0_l.append(ry0)
            roi_rw_l.append(rw)
            roi_rh_l.append(rh)
            roi_mx0_l.append(mx0)
            roi_my0_l.append(my0)
            roi_bmx_l.append(mx1 - mx0)
            roi_bmy_l.append(my1 - my0)
            roi_rgb_off_l.append(tot_rgb)
            tot_rgb += ((rw * rh * 3 + 15) // 16) * 16
        if cur_rids:
            valid_idx.append(idx)
            hdrs.append(hdr)
            roi_slices_by_orig[idx] = cur_rids

    n_b = len(valid_idx)
    n_rois = len(roi_img_l)
    if n_b == 0 or n_rois == 0:
        return None

    raw_offs = np.zeros(n_b, dtype=np.int64)
    raw_lens = np.zeros(n_b, dtype=np.int32)
    dst_offs = np.zeros(n_b, dtype=np.int64)
    tot_raw = 0
    tot_dst = 0
    for i, (idx, hdr) in enumerate(zip(valid_idx, hdrs)):
        raw = raw_items[idx]
        assert raw is not None
        rlen = len(raw) - hdr.ecs_offset
        raw_offs[i] = tot_raw
        raw_lens[i] = rlen
        tot_raw += rlen
        dst_offs[i] = tot_dst
        tot_dst += ((rlen + 32 + 15) // 16) * 16

    d_raw = _pack_raw_to_gpu(raw_items, valid_idx, hdrs, raw_offs, raw_lens, tot_raw, device, pin_holder)
    d_dst = torch.empty(tot_dst, device=device, dtype=torch.uint8)
    d_raw_offs = torch.from_numpy(raw_offs).to(device, non_blocking=True)
    d_raw_lens = torch.from_numpy(raw_lens).to(device, non_blocking=True)
    d_dst_offs = torch.from_numpy(dst_offs).to(device, non_blocking=True)
    d_out_nbytes = torch.zeros(n_b, device=device, dtype=torch.int32)
    d_err = torch.zeros(n_b, device=device, dtype=torch.int32)

    _gpu_unstuff_batch(
        kernels, d_raw, d_dst, raw_offs, raw_lens, dst_offs,
        d_raw_offs, d_raw_lens, d_dst_offs, d_out_nbytes, d_err, device,
    )
    del d_raw

    out_nbytes_np = d_out_nbytes.cpu().numpy()
    nbits_np = (out_nbytes_np.astype(np.uint64) * 8).astype(np.uint32)
    nsub_np = ((nbits_np.astype(np.int64) + 4095) // 4096).astype(np.int32)
    sub0_np = np.zeros(n_b, dtype=np.int32)
    if n_b > 1:
        np.cumsum(nsub_np[:-1], out=sub0_np[1:])
    tot_sub = int(sub0_np[-1] + nsub_np[-1]) if n_b > 0 else 0
    if tot_sub <= 0:
        return None

    n_blks_per_img = (nsub_np + 255) // 256
    n_grid = int(n_blks_per_img.sum())
    blk_img_np = np.repeat(np.arange(n_b, dtype=np.int32), n_blks_per_img)
    blk_sub_np = np.empty(n_grid, dtype=np.int32)
    pos_b = 0
    for nb_i in n_blks_per_img:
        nb_int = int(nb_i)
        blk_sub_np[pos_b : pos_b + nb_int] = np.arange(0, nb_int * 256, 256, dtype=np.int32)
        pos_b += nb_int

    tabs_bytes = b"".join(h.tabs_bytes for h in hdrs)
    d_tabs = torch.from_numpy(np.frombuffer(tabs_bytes, dtype=np.uint8).copy()).to(device, non_blocking=True)
    qt_all = np.concatenate([h.qt_f32.reshape(-1) for h in hdrs], axis=0)
    d_qt = torch.from_numpy(qt_all).to(device, non_blocking=True)

    d_blk_img = torch.from_numpy(blk_img_np).to(device, non_blocking=True)
    d_blk_sub = torch.from_numpy(blk_sub_np).to(device, non_blocking=True)
    d_sub0 = torch.from_numpy(sub0_np).to(device, non_blocking=True)
    d_nsub = torch.from_numpy(nsub_np).to(device, non_blocking=True)
    d_nbits = torch.from_numpy(nbits_np.view(np.int32)).to(device, non_blocking=True)

    d_ent = torch.empty((tot_sub, 3), device=device, dtype=torch.int32)
    d_ext = torch.empty((tot_sub, 3), device=device, dtype=torch.int32)
    d_cnt = torch.empty((tot_sub,), device=device, dtype=torch.int32)
    d_base = torch.empty((tot_sub,), device=device, dtype=torch.int64)
    d_active = torch.empty((tot_sub,), device=device, dtype=torch.uint8)
    d_changed = torch.zeros((1,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_init_batch_420"],
        (n_grid, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_blk_img.data_ptr()),
            ctypes.c_void_p(d_blk_sub.data_ptr()),
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_ent.data_ptr()),
            ctypes.c_void_p(d_active.data_ptr()),
        ),
        device,
    )

    converged = False
    _sync_chk = (5, 7, 9, 12, 16, 22, 31)
    for it in range(32):
        if it in _sync_chk:
            d_changed.zero_()
        launch_kernel(
            kernels["k_sync_batch_420"],
            (n_grid, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_dst.data_ptr()),
                ctypes.c_void_p(d_dst_offs.data_ptr()),
                ctypes.c_void_p(d_nbits.data_ptr()),
                ctypes.c_void_p(d_tabs.data_ptr()),
                ctypes.c_void_p(d_blk_img.data_ptr()),
                ctypes.c_void_p(d_blk_sub.data_ptr()),
                ctypes.c_void_p(d_sub0.data_ptr()),
                ctypes.c_void_p(d_nsub.data_ptr()),
                ctypes.c_void_p(d_ent.data_ptr()),
                ctypes.c_void_p(d_ext.data_ptr()),
                ctypes.c_void_p(d_cnt.data_ptr()),
                ctypes.c_void_p(d_active.data_ptr()),
            ),
            device,
        )
        launch_kernel(
            kernels["k_link_batch_420"],
            (n_grid, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_blk_img.data_ptr()),
                ctypes.c_void_p(d_blk_sub.data_ptr()),
                ctypes.c_void_p(d_sub0.data_ptr()),
                ctypes.c_void_p(d_nsub.data_ptr()),
                ctypes.c_void_p(d_ent.data_ptr()),
                ctypes.c_void_p(d_ext.data_ptr()),
                ctypes.c_void_p(d_active.data_ptr()),
                ctypes.c_void_p(d_changed.data_ptr()),
            ),
            device,
        )
        if it in _sync_chk and int(d_changed.item()) == 0:
            converged = True
            break
    if not converged:
        return None

    launch_kernel(
        kernels["k_scan_cnt_batch_420"],
        (n_b, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_cnt.data_ptr()),
            ctypes.c_void_p(d_base.data_ptr()),
        ),
        device,
    )

    nblocks_np = np.array([h.nblocks for h in hdrs], dtype=np.int64)
    mcux_np = np.array([h.mcux for h in hdrs], dtype=np.int32)
    nmcu_np = np.array([h.mcux * h.mcuy for h in hdrs], dtype=np.int32)
    W_np = np.array([h.width for h in hdrs], dtype=np.int32)
    H_np = np.array([h.height for h in hdrs], dtype=np.int32)
    dcd_c0_np = np.zeros(n_b, dtype=np.int64)
    if n_b > 1:
        np.cumsum(nmcu_np[:-1].astype(np.int64), out=dcd_c0_np[1:])
    tot_nmcu = int(dcd_c0_np[-1] + nmcu_np[-1])
    max_nmcu = int(nmcu_np.max())

    roi_img_np = np.asarray(roi_img_l, dtype=np.int32)
    roi_rx0_np = np.asarray(roi_rx0_l, dtype=np.int32)
    roi_ry0_np = np.asarray(roi_ry0_l, dtype=np.int32)
    roi_rw_np = np.asarray(roi_rw_l, dtype=np.int32)
    roi_rh_np = np.asarray(roi_rh_l, dtype=np.int32)
    roi_mx0_np = np.asarray(roi_mx0_l, dtype=np.int32)
    roi_my0_np = np.asarray(roi_my0_l, dtype=np.int32)
    roi_bmx_np = np.asarray(roi_bmx_l, dtype=np.int32)
    roi_bmy_np = np.asarray(roi_bmy_l, dtype=np.int32)
    roi_rgb_off_np = np.asarray(roi_rgb_off_l, dtype=np.int64)

    d_nblocks = torch.from_numpy(nblocks_np).to(device, non_blocking=True)
    d_mcux = torch.from_numpy(mcux_np).to(device, non_blocking=True)
    d_nmcu = torch.from_numpy(nmcu_np).to(device, non_blocking=True)
    d_dcd_c0 = torch.from_numpy(dcd_c0_np).to(device, non_blocking=True)
    d_W = torch.from_numpy(W_np).to(device, non_blocking=True)
    d_H = torch.from_numpy(H_np).to(device, non_blocking=True)

    d_roi_img = torch.from_numpy(roi_img_np).to(device, non_blocking=True)
    d_roi_mx0 = torch.from_numpy(roi_mx0_np).to(device, non_blocking=True)
    d_roi_my0 = torch.from_numpy(roi_my0_np).to(device, non_blocking=True)
    d_roi_bmx = torch.from_numpy(roi_bmx_np).to(device, non_blocking=True)
    d_roi_bmy = torch.from_numpy(roi_bmy_np).to(device, non_blocking=True)
    d_roi_rx0 = torch.from_numpy(roi_rx0_np).to(device, non_blocking=True)
    d_roi_ry0 = torch.from_numpy(roi_ry0_np).to(device, non_blocking=True)
    d_roi_rw = torch.from_numpy(roi_rw_np).to(device, non_blocking=True)
    d_roi_rh = torch.from_numpy(roi_rh_np).to(device, non_blocking=True)
    d_roi_rgb_off = torch.from_numpy(roi_rgb_off_np).to(device, non_blocking=True)

    # Mark unique active MCUs across all ROIs of all images -> dense slot index [0..tot_slots-1]
    d_mcu_mask = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    max_roi_mcus = int((roi_bmx_np * roi_bmy_np).max())
    launch_kernel(
        kernels["k_mark_roi_mcus"],
        ((max_roi_mcus + 255) // 256, n_rois, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_roi_img.data_ptr()),
            ctypes.c_void_p(d_roi_mx0.data_ptr()),
            ctypes.c_void_p(d_roi_my0.data_ptr()),
            ctypes.c_void_p(d_roi_bmx.data_ptr()),
            ctypes.c_void_p(d_roi_bmy.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_mcux.data_ptr()),
            ctypes.c_void_p(d_mcu_mask.data_ptr()),
        ),
        device,
    )
    d_cs = torch.cumsum(d_mcu_mask, dim=0, dtype=torch.int32)
    tot_slots = int(d_cs[-1].item())
    if tot_slots <= 0:
        return None
    d_mcu_slot = torch.where(d_mcu_mask > 0, d_cs - 1, -1)
    del d_mcu_mask, d_cs

    d_slot_img = torch.empty((tot_slots,), device=device, dtype=torch.int32)
    d_slot_mcu = torch.empty((tot_slots,), device=device, dtype=torch.int32)
    launch_kernel(
        kernels["k_invert_mcu_slots"],
        ((max_nmcu + 255) // 256, n_b, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_nmcu.data_ptr()),
            ctypes.c_void_p(d_mcu_slot.data_ptr()),
            ctypes.c_void_p(d_slot_img.data_ptr()),
            ctypes.c_void_p(d_slot_mcu.data_ptr()),
        ),
        device,
    )

    d_coef = torch.empty((tot_slots * 6 * 64,), device=device, dtype=torch.int16)
    d_dcd_y = torch.zeros((tot_nmcu * 4,), device=device, dtype=torch.int32)
    d_dcd_cb = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    d_dcd_cr = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    d_done = torch.zeros((n_b,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_decode_batch_420_slots"],
        (n_grid, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dst.data_ptr()),
            ctypes.c_void_p(d_dst_offs.data_ptr()),
            ctypes.c_void_p(d_nbits.data_ptr()),
            ctypes.c_void_p(d_tabs.data_ptr()),
            ctypes.c_void_p(d_blk_img.data_ptr()),
            ctypes.c_void_p(d_blk_sub.data_ptr()),
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_nblocks.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_mcu_slot.data_ptr()),
            ctypes.c_void_p(d_ent.data_ptr()),
            ctypes.c_void_p(d_base.data_ptr()),
            ctypes.c_void_p(d_coef.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
            ctypes.c_void_p(d_err.data_ptr()),
            ctypes.c_void_p(d_done.data_ptr()),
        ),
        device,
    )
    del d_dst, d_ent, d_ext, d_cnt, d_base, d_active

    launch_kernel(
        kernels["k_scan_dc_batch_3comp"],
        (3, n_b, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_nmcu.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
        ),
        device,
    )

    d_y_slots = torch.empty((tot_slots * 256,), device=device, dtype=torch.uint8)
    d_cb_slots = torch.empty((tot_slots * 64,), device=device, dtype=torch.uint8)
    d_cr_slots = torch.empty((tot_slots * 64,), device=device, dtype=torch.uint8)

    launch_kernel(
        kernels["k_idct_slots_420"],
        ((tot_slots * 6 + 127) // 128, 1, 1),
        (128, 1, 1),
        (
            ctypes.c_void_p(d_coef.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
            ctypes.c_void_p(d_qt.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_slot_img.data_ptr()),
            ctypes.c_void_p(d_slot_mcu.data_ptr()),
            ctypes.c_int(tot_slots),
            ctypes.c_void_p(d_y_slots.data_ptr()),
            ctypes.c_void_p(d_cb_slots.data_ptr()),
            ctypes.c_void_p(d_cr_slots.data_ptr()),
        ),
        device,
    )
    del d_coef, d_dcd_y, d_dcd_cb, d_dcd_cr, d_slot_img, d_slot_mcu

    d_out_rgbs = torch.empty((tot_rgb,), device=device, dtype=torch.uint8)
    max_rw = int(roi_rw_np.max())
    max_rh = int(roi_rh_np.max())
    launch_kernel(
        kernels["k_ycbcr_to_rgb_multi_roi"],
        ((max_rw + 15) // 16, (max_rh + 15) // 16, n_rois),
        (16, 16, 1),
        (
            ctypes.c_void_p(d_y_slots.data_ptr()),
            ctypes.c_void_p(d_cb_slots.data_ptr()),
            ctypes.c_void_p(d_cr_slots.data_ptr()),
            ctypes.c_void_p(d_mcu_slot.data_ptr()),
            ctypes.c_void_p(d_out_rgbs.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_mcux.data_ptr()),
            ctypes.c_void_p(d_W.data_ptr()),
            ctypes.c_void_p(d_H.data_ptr()),
            ctypes.c_void_p(d_roi_img.data_ptr()),
            ctypes.c_void_p(d_roi_rx0.data_ptr()),
            ctypes.c_void_p(d_roi_ry0.data_ptr()),
            ctypes.c_void_p(d_roi_rw.data_ptr()),
            ctypes.c_void_p(d_roi_rh.data_ptr()),
            ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
        ),
        device,
    )
    del d_y_slots, d_cb_slots, d_cr_slots, d_mcu_slot

    err_np = d_err.cpu().numpy()
    done_np = d_done.cpu().numpy()
    img_ok_arr = (err_np == 0) & (done_np != 0)
    roi_ok_np = img_ok_arr[roi_img_np]
    img_ok_by_orig = {orig_idx: bool(img_ok_arr[i]) for i, orig_idx in enumerate(valid_idx)}
    return GpuMultiRoiBatch(
        d_out_rgbs=d_out_rgbs,
        d_roi_rgb_off=d_roi_rgb_off,
        d_roi_rw=d_roi_rw,
        d_roi_rh=d_roi_rh,
        roi_rgb_off_np=roi_rgb_off_np,
        roi_rx0_np=roi_rx0_np,
        roi_ry0_np=roi_ry0_np,
        roi_rw_np=roi_rw_np,
        roi_rh_np=roi_rh_np,
        roi_ok_np=roi_ok_np,
        img_ok_by_orig=img_ok_by_orig,
        roi_slices_by_orig=roi_slices_by_orig,
    )


def warmup_gjpeg_kernels_async(device: torch.device) -> None:
    if device.type != "cuda":
        return

    def _bg() -> None:
        try:
            get_gjpeg_kernels(device)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


def decode_batch_420_gpu_rois(
    raw_items: Sequence[bytes | None],
    rois: Sequence[tuple[int, int, int, int] | None],
    device: torch.device,
    pin_holder: list[torch.Tensor | None] | None = None,
) -> list[tuple[np.ndarray, int, int] | None]:
    """Batch-decode baseline 4:2:0 JPEGs on GPU, reconstructing only each image's ROI box.

    Returns a list aligned with `raw_items` of `(rgb_u8_roi, rx0, ry0)` or `None` (caller falls back to CPU).
    """
    n_in = len(raw_items)
    results: list[tuple[np.ndarray, int, int] | None] = [None] * n_in
    if n_in == 0 or device.type != "cuda":
        return results
    kernels = get_gjpeg_kernels(device)
    if kernels is None:
        return results

    # 1. Parse headers on CPU (~0.3ms/img)
    valid_idx: list[int] = []
    hdrs: list[JpegHeader420] = []
    clamped_rois: list[tuple[int, int, int, int]] = []
    for idx, (raw, roi) in enumerate(zip(raw_items, rois)):
        if not raw:
            continue
        hdr = parse_jpeg_420(raw)
        if hdr is None or len(raw) <= hdr.ecs_offset:
            continue
        W, H = hdr.width, hdr.height
        if roi is None:
            rx0, ry0, rx1, ry1 = 0, 0, W, H
        else:
            rx0 = max(0, min(W, int(roi[0])))
            ry0 = max(0, min(H, int(roi[1])))
            rx1 = max(rx0, min(W, int(roi[2])))
            ry1 = max(ry0, min(H, int(roi[3])))
            if rx1 <= rx0 or ry1 <= ry0:
                continue
        valid_idx.append(idx)
        hdrs.append(hdr)
        clamped_rois.append((rx0, ry0, rx1, ry1))

    n_b = len(valid_idx)
    if n_b == 0:
        return results

    # 2. Pack raw ECS slices into one contiguous host buffer (zero Python unstuffing!)
    raw_offs = np.zeros(n_b, dtype=np.int64)
    raw_lens = np.zeros(n_b, dtype=np.int32)
    dst_offs = np.zeros(n_b, dtype=np.int64)
    tot_raw = 0
    tot_dst = 0
    for i, (idx, hdr) in enumerate(zip(valid_idx, hdrs)):
        raw = raw_items[idx]
        assert raw is not None
        rlen = len(raw) - hdr.ecs_offset
        raw_offs[i] = tot_raw
        raw_lens[i] = rlen
        tot_raw += rlen
        # Align each unstuffed destination slot to 16 bytes + 32 bytes zero padding
        dst_offs[i] = tot_dst
        tot_dst += ((rlen + 32 + 15) // 16) * 16

    d_raw = _pack_raw_to_gpu(raw_items, valid_idx, hdrs, raw_offs, raw_lens, tot_raw, device, pin_holder)
    d_dst = torch.empty(tot_dst, device=device, dtype=torch.uint8)
    d_raw_offs = torch.from_numpy(raw_offs).to(device, non_blocking=True)
    d_raw_lens = torch.from_numpy(raw_lens).to(device, non_blocking=True)
    d_dst_offs = torch.from_numpy(dst_offs).to(device, non_blocking=True)
    d_out_nbytes = torch.zeros(n_b, device=device, dtype=torch.int32)
    d_err = torch.zeros(n_b, device=device, dtype=torch.int32)

    # 3. GPU-parallel 3-pass coalesced FF00->FF unstuffing across entire batch!
    _gpu_unstuff_batch(
        kernels, d_raw, d_dst, raw_offs, raw_lens, dst_offs,
        d_raw_offs, d_raw_lens, d_dst_offs, d_out_nbytes, d_err, device,
    )
    del d_raw

    # Single tiny D2H to get exact unstuffed lengths -> build segment grid
    out_nbytes_np = d_out_nbytes.cpu().numpy()
    nbits_np = (out_nbytes_np.astype(np.uint64) * 8).astype(np.uint32)
    nsub_np = ((nbits_np.astype(np.int64) + 4095) // 4096).astype(np.int32)
    sub0_np = np.zeros(n_b, dtype=np.int32)
    if n_b > 1:
        np.cumsum(nsub_np[:-1], out=sub0_np[1:])
    tot_sub = int(sub0_np[-1] + nsub_np[-1]) if n_b > 0 else 0
    if tot_sub <= 0:
        return results

    blk_img_l: list[int] = []
    blk_sub_l: list[int] = []
    for i in range(n_b):
        ns = int(nsub_np[i])
        for s0 in range(0, ns, 256):
            blk_img_l.append(i)
            blk_sub_l.append(s0)
    n_grid = len(blk_img_l)

    # Pack per-image tables & ROI/MCU geometry
    tabs_bytes = b"".join(h.tabs_bytes for h in hdrs)
    d_tabs = torch.from_numpy(np.frombuffer(tabs_bytes, dtype=np.uint8).copy()).to(device, non_blocking=True)
    qt_all = np.concatenate([h.qt_f32.reshape(-1) for h in hdrs], axis=0)
    d_qt = torch.from_numpy(qt_all).to(device, non_blocking=True)

    d_blk_img = torch.tensor(blk_img_l, device=device, dtype=torch.int32)
    d_blk_sub = torch.tensor(blk_sub_l, device=device, dtype=torch.int32)
    d_sub0 = torch.from_numpy(sub0_np).to(device, non_blocking=True)
    d_nsub = torch.from_numpy(nsub_np).to(device, non_blocking=True)
    d_nbits = torch.from_numpy(nbits_np.view(np.int32)).to(device, non_blocking=True)

    # 4. Batched self-sync fixed-point convergence across ALL images simultaneously!
    d_ent = torch.empty((tot_sub, 3), device=device, dtype=torch.int32)
    d_ext = torch.empty((tot_sub, 3), device=device, dtype=torch.int32)
    d_cnt = torch.empty((tot_sub,), device=device, dtype=torch.int32)
    d_base = torch.empty((tot_sub,), device=device, dtype=torch.int64)
    d_active = torch.empty((tot_sub,), device=device, dtype=torch.uint8)
    d_changed = torch.zeros((1,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_init_batch_420"],
        (n_grid, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_blk_img.data_ptr()),
            ctypes.c_void_p(d_blk_sub.data_ptr()),
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_ent.data_ptr()),
            ctypes.c_void_p(d_active.data_ptr()),
        ),
        device,
    )

    converged = False
    _sync_chk = (5, 7, 9, 12, 16, 22, 31)
    for it in range(32):
        if it in _sync_chk:
            d_changed.zero_()
        launch_kernel(
            kernels["k_sync_batch_420"],
            (n_grid, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_dst.data_ptr()),
                ctypes.c_void_p(d_dst_offs.data_ptr()),
                ctypes.c_void_p(d_nbits.data_ptr()),
                ctypes.c_void_p(d_tabs.data_ptr()),
                ctypes.c_void_p(d_blk_img.data_ptr()),
                ctypes.c_void_p(d_blk_sub.data_ptr()),
                ctypes.c_void_p(d_sub0.data_ptr()),
                ctypes.c_void_p(d_nsub.data_ptr()),
                ctypes.c_void_p(d_ent.data_ptr()),
                ctypes.c_void_p(d_ext.data_ptr()),
                ctypes.c_void_p(d_cnt.data_ptr()),
                ctypes.c_void_p(d_active.data_ptr()),
            ),
            device,
        )
        launch_kernel(
            kernels["k_link_batch_420"],
            (n_grid, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_blk_img.data_ptr()),
                ctypes.c_void_p(d_blk_sub.data_ptr()),
                ctypes.c_void_p(d_sub0.data_ptr()),
                ctypes.c_void_p(d_nsub.data_ptr()),
                ctypes.c_void_p(d_ent.data_ptr()),
                ctypes.c_void_p(d_ext.data_ptr()),
                ctypes.c_void_p(d_active.data_ptr()),
                ctypes.c_void_p(d_changed.data_ptr()),
            ),
            device,
        )
        if it in _sync_chk and int(d_changed.item()) == 0:
            converged = True
            break
    if not converged:
        return results

    launch_kernel(
        kernels["k_scan_cnt_batch_420"],
        (n_b, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_cnt.data_ptr()),
            ctypes.c_void_p(d_base.data_ptr()),
        ),
        device,
    )

    # 5. Compute compact ROI MCU layout for all images in batch
    nblocks_np = np.array([h.nblocks for h in hdrs], dtype=np.int64)
    mcux_np = np.array([h.mcux for h in hdrs], dtype=np.int32)
    nmcu_np = np.array([h.mcux * h.mcuy for h in hdrs], dtype=np.int32)
    W_np = np.array([h.width for h in hdrs], dtype=np.int32)
    H_np = np.array([h.height for h in hdrs], dtype=np.int32)

    mcu_x0_np = np.zeros(n_b, dtype=np.int32)
    mcu_y0_np = np.zeros(n_b, dtype=np.int32)
    box_mcux_np = np.zeros(n_b, dtype=np.int32)
    box_mcuy_np = np.zeros(n_b, dtype=np.int32)
    rx0_np = np.zeros(n_b, dtype=np.int32)
    ry0_np = np.zeros(n_b, dtype=np.int32)
    rw_np = np.zeros(n_b, dtype=np.int32)
    rh_np = np.zeros(n_b, dtype=np.int32)
    coef_mcu0_np = np.zeros(n_b, dtype=np.int64)
    dcd_c0_np = np.zeros(n_b, dtype=np.int64)
    y_off_np = np.zeros(n_b, dtype=np.int64)
    c_off_np = np.zeros(n_b, dtype=np.int64)
    rgb_off_np = np.zeros(n_b, dtype=np.int64)

    tot_coef_mcus = 0
    tot_nmcu = 0
    tot_y = 0
    tot_c = 0
    tot_rgb = 0
    max_box_blks = 0
    max_rw = 0
    max_rh = 0
    for i, (h, (rx0, ry0, rx1, ry1)) in enumerate(zip(hdrs, clamped_rois)):
        mx0 = max(0, (rx0 // 16) - 1)
        my0 = max(0, (ry0 // 16) - 1)
        mx1 = min(h.mcux, ((rx1 + 15) // 16) + 1)
        my1 = min(h.mcuy, ((ry1 + 15) // 16) + 1)
        bmx, bmy = mx1 - mx0, my1 - my0
        n_box = bmx * bmy
        rw, rh = rx1 - rx0, ry1 - ry0
        mcu_x0_np[i], mcu_y0_np[i] = mx0, my0
        box_mcux_np[i], box_mcuy_np[i] = bmx, bmy
        rx0_np[i], ry0_np[i], rw_np[i], rh_np[i] = rx0, ry0, rw, rh
        coef_mcu0_np[i] = tot_coef_mcus
        dcd_c0_np[i] = tot_nmcu
        y_off_np[i] = tot_y
        c_off_np[i] = tot_c
        rgb_off_np[i] = tot_rgb
        tot_coef_mcus += n_box
        tot_nmcu += h.mcux * h.mcuy
        tot_y += n_box * 256
        tot_c += n_box * 64
        tot_rgb += rw * rh * 3
        max_box_blks = max(max_box_blks, n_box * 6)
        max_rw = max(max_rw, rw)
        max_rh = max(max_rh, rh)

    d_nblocks = torch.from_numpy(nblocks_np).to(device, non_blocking=True)
    d_mcux = torch.from_numpy(mcux_np).to(device, non_blocking=True)
    d_nmcu = torch.from_numpy(nmcu_np).to(device, non_blocking=True)
    d_mcu_x0 = torch.from_numpy(mcu_x0_np).to(device, non_blocking=True)
    d_mcu_y0 = torch.from_numpy(mcu_y0_np).to(device, non_blocking=True)
    d_box_mcux = torch.from_numpy(box_mcux_np).to(device, non_blocking=True)
    d_box_mcuy = torch.from_numpy(box_mcuy_np).to(device, non_blocking=True)
    d_coef_mcu0 = torch.from_numpy(coef_mcu0_np).to(device, non_blocking=True)
    d_dcd_c0 = torch.from_numpy(dcd_c0_np).to(device, non_blocking=True)

    d_coef = torch.empty((max(1, tot_coef_mcus) * 6 * 64,), device=device, dtype=torch.int16)
    d_dcd_y = torch.zeros((tot_nmcu * 4,), device=device, dtype=torch.int32)
    d_dcd_cb = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    d_dcd_cr = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    d_done = torch.zeros((n_b,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_decode_batch_420"],
        (n_grid, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dst.data_ptr()),
            ctypes.c_void_p(d_dst_offs.data_ptr()),
            ctypes.c_void_p(d_nbits.data_ptr()),
            ctypes.c_void_p(d_tabs.data_ptr()),
            ctypes.c_void_p(d_blk_img.data_ptr()),
            ctypes.c_void_p(d_blk_sub.data_ptr()),
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_nblocks.data_ptr()),
            ctypes.c_void_p(d_mcux.data_ptr()),
            ctypes.c_void_p(d_mcu_x0.data_ptr()),
            ctypes.c_void_p(d_mcu_y0.data_ptr()),
            ctypes.c_void_p(d_box_mcux.data_ptr()),
            ctypes.c_void_p(d_box_mcuy.data_ptr()),
            ctypes.c_void_p(d_coef_mcu0.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_ent.data_ptr()),
            ctypes.c_void_p(d_base.data_ptr()),
            ctypes.c_int(1),
            ctypes.c_void_p(d_qt.data_ptr()),
            ctypes.c_void_p(d_coef.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
            ctypes.c_void_p(d_err.data_ptr()),
            ctypes.c_void_p(d_done.data_ptr()),
        ),
        device,
    )

    launch_kernel(
        kernels["k_scan_dc_batch_3comp"],
        (3, n_b, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_nmcu.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
        ),
        device,
    )

    d_y_planes = torch.empty((tot_y,), device=device, dtype=torch.uint8)
    d_cb_planes = torch.empty((tot_c,), device=device, dtype=torch.uint8)
    d_cr_planes = torch.empty((tot_c,), device=device, dtype=torch.uint8)
    d_y_off = torch.from_numpy(y_off_np).to(device, non_blocking=True)
    d_c_off = torch.from_numpy(c_off_np).to(device, non_blocking=True)

    launch_kernel(
        kernels["k_idct_box_batch_420"],
        ((max_box_blks + 127) // 128, n_b, 1),
        (128, 1, 1),
        (
            ctypes.c_void_p(d_coef.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
            ctypes.c_void_p(d_qt.data_ptr()),
            ctypes.c_void_p(d_y_planes.data_ptr()),
            ctypes.c_void_p(d_cb_planes.data_ptr()),
            ctypes.c_void_p(d_cr_planes.data_ptr()),
            ctypes.c_void_p(d_mcux.data_ptr()),
            ctypes.c_void_p(d_mcu_x0.data_ptr()),
            ctypes.c_void_p(d_mcu_y0.data_ptr()),
            ctypes.c_void_p(d_box_mcux.data_ptr()),
            ctypes.c_void_p(d_box_mcuy.data_ptr()),
            ctypes.c_void_p(d_coef_mcu0.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_y_off.data_ptr()),
            ctypes.c_void_p(d_c_off.data_ptr()),
        ),
        device,
    )

    d_out_rgbs = torch.empty((tot_rgb,), device=device, dtype=torch.uint8)
    d_rgb_off = torch.from_numpy(rgb_off_np).to(device, non_blocking=True)
    d_rx0 = torch.from_numpy(rx0_np).to(device, non_blocking=True)
    d_ry0 = torch.from_numpy(ry0_np).to(device, non_blocking=True)
    d_rw = torch.from_numpy(rw_np).to(device, non_blocking=True)
    d_rh = torch.from_numpy(rh_np).to(device, non_blocking=True)
    d_W = torch.from_numpy(W_np).to(device, non_blocking=True)
    d_H = torch.from_numpy(H_np).to(device, non_blocking=True)

    launch_kernel(
        kernels["k_ycbcr_to_rgb_batch_fancy"],
        ((max_rw + 15) // 16, (max_rh + 15) // 16, n_b),
        (16, 16, 1),
        (
            ctypes.c_void_p(d_y_planes.data_ptr()),
            ctypes.c_void_p(d_cb_planes.data_ptr()),
            ctypes.c_void_p(d_cr_planes.data_ptr()),
            ctypes.c_void_p(d_out_rgbs.data_ptr()),
            ctypes.c_void_p(d_y_off.data_ptr()),
            ctypes.c_void_p(d_c_off.data_ptr()),
            ctypes.c_void_p(d_rgb_off.data_ptr()),
            ctypes.c_void_p(d_box_mcux.data_ptr()),
            ctypes.c_void_p(d_box_mcuy.data_ptr()),
            ctypes.c_void_p(d_mcu_x0.data_ptr()),
            ctypes.c_void_p(d_mcu_y0.data_ptr()),
            ctypes.c_void_p(d_rx0.data_ptr()),
            ctypes.c_void_p(d_ry0.data_ptr()),
            ctypes.c_void_p(d_rw.data_ptr()),
            ctypes.c_void_p(d_rh.data_ptr()),
            ctypes.c_void_p(d_W.data_ptr()),
            ctypes.c_void_p(d_H.data_ptr()),
        ),
        device,
    )

    # Single combined D2H for status + all RGB ROIs!
    err_np = d_err.cpu().numpy()
    done_np = d_done.cpu().numpy()
    h_rgbs = d_out_rgbs.cpu().numpy()

    for i, orig_idx in enumerate(valid_idx):
        if int(err_np[i]) != 0 or int(done_np[i]) == 0:
            continue
        o = int(rgb_off_np[i])
        rw, rh = int(rw_np[i]), int(rh_np[i])
        roi_arr = h_rgbs[o : o + rw * rh * 3].reshape(rh, rw, 3)
        results[orig_idx] = (roi_arr, int(rx0_np[i]), int(ry0_np[i]))
    return results


@dataclass
class GpuRgb4Batch:
    """GPU-resident decoded 1/4-scale RGB batch (zero D2H until caller requests it!)."""
    d_out_rgb4: torch.Tensor
    rgb_off_np: np.ndarray
    w4_np: np.ndarray
    h4_np: np.ndarray
    orig_idx_to_slot: dict[int, int]

    def get_gpu_hwc(self, orig_idx: int) -> torch.Tensor | None:
        slot = self.orig_idx_to_slot.get(orig_idx)
        if slot is None:
            return None
        o = int(self.rgb_off_np[slot])
        w4, h4 = int(self.w4_np[slot]), int(self.h4_np[slot])
        return self.d_out_rgb4[o : o + w4 * h4 * 3].view(h4, w4, 3)

    def get_gpu_nchw_f32(self, orig_idx: int) -> torch.Tensor | None:
        hwc = self.get_gpu_hwc(orig_idx)
        if hwc is None:
            return None
        return hwc.permute(2, 0, 1).unsqueeze(0).float()

    def to_cpu_list(self, n_in: int) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = [None] * n_in
        if not self.orig_idx_to_slot:
            return out
        h_rgb = self.d_out_rgb4.cpu().numpy()
        for orig_idx, slot in self.orig_idx_to_slot.items():
            o = int(self.rgb_off_np[slot])
            ws, hs = int(self.w4_np[slot]), int(self.h4_np[slot])
            out[orig_idx] = h_rgb[o : o + ws * hs * 3].reshape(hs, ws, 3)
        return out


@dataclass
class GpuJpegPreSyncChunk:
    """VRAM-resident unstuffed + self-synced + DC-scanned JPEG batch from Tier0a for zero-redundancy Tier0b ROI decode."""
    d_dst: torch.Tensor
    d_dst_offs: torch.Tensor
    d_nbits: torch.Tensor
    d_tabs: torch.Tensor
    d_qt: torch.Tensor
    d_sub0: torch.Tensor
    d_nsub: torch.Tensor
    d_nblocks: torch.Tensor
    d_mcux: torch.Tensor
    d_nmcu: torch.Tensor
    d_dcd_c0: torch.Tensor
    d_W: torch.Tensor
    d_H: torch.Tensor
    d_ent: torch.Tensor
    d_base: torch.Tensor
    d_dcd_y: torch.Tensor
    d_dcd_cb: torch.Tensor
    d_dcd_cr: torch.Tensor
    d_err: torch.Tensor
    hdrs: list[JpegHeader420]
    nsub_np: np.ndarray
    nmcu_np: np.ndarray
    tot_nmcu: int
    max_nmcu: int
    n_b: int
    nbytes: int

    def select(self, slots: list[int]) -> GpuJpegPreSyncChunk:
        """Compact packed per-image streams, rebasing the three offset tables."""
        from dataclasses import replace

        idx = torch.tensor(slots, device=self.d_dst.device)
        dst = self.d_dst_offs.cpu().tolist() + [self.d_dst.numel()]
        sub = np.r_[0, self.nsub_np.cumsum()]
        mcu = np.r_[0, self.nmcu_np.cumsum()]

        def pack(t, offsets, stride=1):
            return torch.cat([t[int(offsets[i])*stride:int(offsets[i+1])*stride] for i in slots])

        def starts(counts, ref):
            return torch.as_tensor(np.r_[0, np.cumsum(counts)[:-1]], dtype=ref.dtype, device=ref.device)

        nsub, nmcu = self.nsub_np[slots], self.nmcu_np[slots]
        data = dict(
            d_dst=pack(self.d_dst, dst), d_ent=pack(self.d_ent, sub), d_base=pack(self.d_base, sub),
            d_dcd_y=pack(self.d_dcd_y, mcu, 4), d_dcd_cb=pack(self.d_dcd_cb, mcu),
            d_dcd_cr=pack(self.d_dcd_cr, mcu),
            d_dst_offs=starts([dst[i+1] - dst[i] for i in slots], self.d_dst_offs),
            d_sub0=starts(nsub, self.d_sub0), d_dcd_c0=starts(nmcu, self.d_dcd_c0),
        )
        for name in ("d_nbits", "d_tabs", "d_qt", "d_nsub", "d_nblocks", "d_mcux", "d_nmcu", "d_W", "d_H", "d_err"):
            data[name] = getattr(self, name).view(self.n_b, -1).index_select(0, idx).flatten()
        return replace(self, **data, hdrs=[self.hdrs[i] for i in slots], nsub_np=nsub,
                       nmcu_np=nmcu, tot_nmcu=int(nmcu.sum()), max_nmcu=int(nmcu.max()),
                       n_b=len(slots), nbytes=sum(t.numel() * t.element_size() for t in data.values()))


class GpuJpegPreSyncCache:
    """Bounded Tier-0 VRAM cache holding pre-synced 4:2:0 bitstreams & DC planes across Tier0a -> Tier0b."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0
        self.chunks: list[GpuJpegPreSyncChunk] = []
        self.key_map: dict[object, tuple[int, int]] = {}

    def can_add(self, nbytes: int) -> bool:
        return self.max_bytes > 0 and (self.used_bytes + nbytes) <= self.max_bytes

    def add_chunk(self, chunk: GpuJpegPreSyncChunk, ok_key_to_local: dict[object, int]) -> None:
        if not ok_key_to_local or not self.can_add(chunk.nbytes):
            return
        cid = len(self.chunks)
        self.chunks.append(chunk)
        self.used_bytes += chunk.nbytes
        for ck, loc_i in ok_key_to_local.items():
            self.key_map[ck] = (cid, loc_i)

    def clear(self) -> None:
        self.chunks.clear()
        self.key_map.clear()
        self.used_bytes = 0


def decode_batch_420_gpu_multi_rois_presynced(
    presync_cache: GpuJpegPreSyncCache,
    cache_keys: Sequence[object],
    roi_lists: Sequence[Sequence[tuple[int, int, int, int] | None]],
    device: torch.device,
) -> tuple[list[tuple[list[int], GpuMultiRoiBatch]], list[int]]:
    """Decode disjoint ROIs directly from VRAM-resident pre-synced Tier0a chunks.

    Skips _pack_raw_to_gpu, H2D, _gpu_unstuff_batch, k_sync loop, k_scan_cnt, and k_scan_dc!
    Returns (list of (orig_idx_list, GpuMultiRoiBatch), uncached_orig_indices).
    """
    n_in = len(cache_keys)
    if n_in == 0 or device.type != "cuda" or not presync_cache.key_map:
        return [], list(range(n_in))
    kernels = get_gjpeg_kernels(device)
    if kernels is None:
        return [], list(range(n_in))

    by_chunk: dict[int, list[tuple[int, int]]] = {}
    uncached: list[int] = []
    for orig_idx, (ck, rlist) in enumerate(zip(cache_keys, roi_lists)):
        if not rlist:
            continue
        hit = presync_cache.key_map.get(ck)
        if hit is None:
            uncached.append(orig_idx)
        else:
            by_chunk.setdefault(hit[0], []).append((orig_idx, hit[1]))

    batches_out: list[tuple[list[int], GpuMultiRoiBatch]] = []
    for cid, items in by_chunk.items():
        chunk = presync_cache.chunks[cid]
        roi_img_l: list[int] = []
        roi_rx0_l: list[int] = []
        roi_ry0_l: list[int] = []
        roi_rw_l: list[int] = []
        roi_rh_l: list[int] = []
        roi_mx0_l: list[int] = []
        roi_my0_l: list[int] = []
        roi_bmx_l: list[int] = []
        roi_bmy_l: list[int] = []
        roi_rgb_off_l: list[int] = []
        roi_slices_by_orig: dict[int, list[int]] = {}
        img_ok_by_orig: dict[int, bool] = {}
        orig_idxs_used: list[int] = []
        active_locals: list[int] = []
        tot_rgb = 0

        for sub_pos, (orig_idx, loc_i) in enumerate(items):
            hdr = chunk.hdrs[loc_i]
            W, H = hdr.width, hdr.height
            cur_rids: list[int] = []
            for roi in roi_lists[orig_idx]:
                if roi is None:
                    rx0, ry0, rx1, ry1 = 0, 0, W, H
                else:
                    rx0 = max(0, min(W, int(roi[0])))
                    ry0 = max(0, min(H, int(roi[1])))
                    rx1 = max(rx0, min(W, int(roi[2])))
                    ry1 = max(ry0, min(H, int(roi[3])))
                    if rx1 <= rx0 or ry1 <= ry0:
                        continue
                mx0 = max(0, (rx0 // 16) - 1)
                my0 = max(0, (ry0 // 16) - 1)
                mx1 = min(hdr.mcux, ((rx1 + 15) // 16) + 1)
                my1 = min(hdr.mcuy, ((ry1 + 15) // 16) + 1)
                rw, rh = rx1 - rx0, ry1 - ry0
                rid = len(roi_img_l)
                cur_rids.append(rid)
                roi_img_l.append(loc_i)
                roi_rx0_l.append(rx0)
                roi_ry0_l.append(ry0)
                roi_rw_l.append(rw)
                roi_rh_l.append(rh)
                roi_mx0_l.append(mx0)
                roi_my0_l.append(my0)
                roi_bmx_l.append(mx1 - mx0)
                roi_bmy_l.append(my1 - my0)
                roi_rgb_off_l.append(tot_rgb)
                tot_rgb += ((rw * rh * 3 + 15) // 16) * 16
            if cur_rids:
                out_i = len(orig_idxs_used)
                orig_idxs_used.append(orig_idx)
                active_locals.append(loc_i)
                roi_slices_by_orig[out_i] = cur_rids
                img_ok_by_orig[out_i] = True

        n_rois = len(roi_img_l)
        if n_rois == 0:
            continue

        roi_img_np = np.asarray(roi_img_l, dtype=np.int32)
        roi_rx0_np = np.asarray(roi_rx0_l, dtype=np.int32)
        roi_ry0_np = np.asarray(roi_ry0_l, dtype=np.int32)
        roi_rw_np = np.asarray(roi_rw_l, dtype=np.int32)
        roi_rh_np = np.asarray(roi_rh_l, dtype=np.int32)
        roi_mx0_np = np.asarray(roi_mx0_l, dtype=np.int32)
        roi_my0_np = np.asarray(roi_my0_l, dtype=np.int32)
        roi_bmx_np = np.asarray(roi_bmx_l, dtype=np.int32)
        roi_bmy_np = np.asarray(roi_bmy_l, dtype=np.int32)
        roi_rgb_off_np = np.asarray(roi_rgb_off_l, dtype=np.int64)

        d_roi_img = torch.from_numpy(roi_img_np).to(device, non_blocking=True)
        d_roi_mx0 = torch.from_numpy(roi_mx0_np).to(device, non_blocking=True)
        d_roi_my0 = torch.from_numpy(roi_my0_np).to(device, non_blocking=True)
        d_roi_bmx = torch.from_numpy(roi_bmx_np).to(device, non_blocking=True)
        d_roi_bmy = torch.from_numpy(roi_bmy_np).to(device, non_blocking=True)
        d_roi_rx0 = torch.from_numpy(roi_rx0_np).to(device, non_blocking=True)
        d_roi_ry0 = torch.from_numpy(roi_ry0_np).to(device, non_blocking=True)
        d_roi_rw = torch.from_numpy(roi_rw_np).to(device, non_blocking=True)
        d_roi_rh = torch.from_numpy(roi_rh_np).to(device, non_blocking=True)
        d_roi_rgb_off = torch.from_numpy(roi_rgb_off_np).to(device, non_blocking=True)

        d_mcu_mask = torch.zeros((chunk.tot_nmcu,), device=device, dtype=torch.int32)
        max_roi_mcus = int((roi_bmx_np * roi_bmy_np).max())
        launch_kernel(
            kernels["k_mark_roi_mcus"],
            ((max_roi_mcus + 255) // 256, n_rois, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_roi_img.data_ptr()),
                ctypes.c_void_p(d_roi_mx0.data_ptr()),
                ctypes.c_void_p(d_roi_my0.data_ptr()),
                ctypes.c_void_p(d_roi_bmx.data_ptr()),
                ctypes.c_void_p(d_roi_bmy.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_c0.data_ptr()),
                ctypes.c_void_p(chunk.d_mcux.data_ptr()),
                ctypes.c_void_p(d_mcu_mask.data_ptr()),
            ),
            device,
        )
        d_cs = torch.cumsum(d_mcu_mask, dim=0, dtype=torch.int32)
        tot_slots = int(d_cs[-1].item())
        if tot_slots <= 0:
            del d_mcu_mask, d_cs
            continue
        d_mcu_slot = torch.where(d_mcu_mask > 0, d_cs - 1, -1)
        del d_mcu_mask, d_cs

        d_slot_img = torch.empty((tot_slots,), device=device, dtype=torch.int32)
        d_slot_mcu = torch.empty((tot_slots,), device=device, dtype=torch.int32)
        launch_kernel(
            kernels["k_invert_mcu_slots"],
            ((chunk.max_nmcu + 255) // 256, chunk.n_b, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(chunk.d_dcd_c0.data_ptr()),
                ctypes.c_void_p(chunk.d_nmcu.data_ptr()),
                ctypes.c_void_p(d_mcu_slot.data_ptr()),
                ctypes.c_void_p(d_slot_img.data_ptr()),
                ctypes.c_void_p(d_slot_mcu.data_ptr()),
            ),
            device,
        )

        # Build compact bitstream block grid ONLY for active_locals in this wave!
        uniq_locals = sorted(set(active_locals))
        act_blks = np.array([(int(chunk.nsub_np[li]) + 255) // 256 for li in uniq_locals], dtype=np.int32)
        n_grid_act = int(act_blks.sum())
        blk_img_np = np.repeat(np.asarray(uniq_locals, dtype=np.int32), act_blks)
        blk_sub_np = np.empty(n_grid_act, dtype=np.int32)
        pos_b = 0
        for nb_i in act_blks:
            nb_int = int(nb_i)
            blk_sub_np[pos_b : pos_b + nb_int] = np.arange(0, nb_int * 256, 256, dtype=np.int32)
            pos_b += nb_int
        d_blk_img_a = torch.from_numpy(blk_img_np).to(device, non_blocking=True)
        d_blk_sub_a = torch.from_numpy(blk_sub_np).to(device, non_blocking=True)

        d_coef = torch.empty((tot_slots * 6 * 64,), device=device, dtype=torch.int16)
        d_done_tmp = torch.zeros((chunk.n_b,), device=device, dtype=torch.int32)
        launch_kernel(
            kernels["k_decode_batch_420_slots"],
            (n_grid_act, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(chunk.d_dst.data_ptr()),
                ctypes.c_void_p(chunk.d_dst_offs.data_ptr()),
                ctypes.c_void_p(chunk.d_nbits.data_ptr()),
                ctypes.c_void_p(chunk.d_tabs.data_ptr()),
                ctypes.c_void_p(d_blk_img_a.data_ptr()),
                ctypes.c_void_p(d_blk_sub_a.data_ptr()),
                ctypes.c_void_p(chunk.d_sub0.data_ptr()),
                ctypes.c_void_p(chunk.d_nsub.data_ptr()),
                ctypes.c_void_p(chunk.d_nblocks.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_c0.data_ptr()),
                ctypes.c_void_p(d_mcu_slot.data_ptr()),
                ctypes.c_void_p(chunk.d_ent.data_ptr()),
                ctypes.c_void_p(chunk.d_base.data_ptr()),
                ctypes.c_void_p(d_coef.data_ptr()),
                ctypes.c_void_p(0),  # skip DC writes — chunk.d_dcd_* already prefix-summed!
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                ctypes.c_void_p(chunk.d_err.data_ptr()),
                ctypes.c_void_p(d_done_tmp.data_ptr()),
            ),
            device,
        )
        del d_blk_img_a, d_blk_sub_a, d_done_tmp

        d_y_slots = torch.empty((tot_slots * 256,), device=device, dtype=torch.uint8)
        d_cb_slots = torch.empty((tot_slots * 64,), device=device, dtype=torch.uint8)
        d_cr_slots = torch.empty((tot_slots * 64,), device=device, dtype=torch.uint8)
        launch_kernel(
            kernels["k_idct_slots_420"],
            ((tot_slots * 6 + 127) // 128, 1, 1),
            (128, 1, 1),
            (
                ctypes.c_void_p(d_coef.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_y.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_cb.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_cr.data_ptr()),
                ctypes.c_void_p(chunk.d_qt.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_c0.data_ptr()),
                ctypes.c_void_p(d_slot_img.data_ptr()),
                ctypes.c_void_p(d_slot_mcu.data_ptr()),
                ctypes.c_int(tot_slots),
                ctypes.c_void_p(d_y_slots.data_ptr()),
                ctypes.c_void_p(d_cb_slots.data_ptr()),
                ctypes.c_void_p(d_cr_slots.data_ptr()),
            ),
            device,
        )
        del d_coef, d_slot_img, d_slot_mcu

        d_out_rgbs = torch.empty((tot_rgb,), device=device, dtype=torch.uint8)
        max_rw = int(roi_rw_np.max())
        max_rh = int(roi_rh_np.max())
        launch_kernel(
            kernels["k_ycbcr_to_rgb_multi_roi"],
            ((max_rw + 15) // 16, (max_rh + 15) // 16, n_rois),
            (16, 16, 1),
            (
                ctypes.c_void_p(d_y_slots.data_ptr()),
                ctypes.c_void_p(d_cb_slots.data_ptr()),
                ctypes.c_void_p(d_cr_slots.data_ptr()),
                ctypes.c_void_p(d_mcu_slot.data_ptr()),
                ctypes.c_void_p(d_out_rgbs.data_ptr()),
                ctypes.c_void_p(chunk.d_dcd_c0.data_ptr()),
                ctypes.c_void_p(chunk.d_mcux.data_ptr()),
                ctypes.c_void_p(chunk.d_W.data_ptr()),
                ctypes.c_void_p(chunk.d_H.data_ptr()),
                ctypes.c_void_p(d_roi_img.data_ptr()),
                ctypes.c_void_p(d_roi_rx0.data_ptr()),
                ctypes.c_void_p(d_roi_ry0.data_ptr()),
                ctypes.c_void_p(d_roi_rw.data_ptr()),
                ctypes.c_void_p(d_roi_rh.data_ptr()),
                ctypes.c_void_p(d_roi_rgb_off.data_ptr()),
            ),
            device,
        )
        del d_y_slots, d_cb_slots, d_cr_slots, d_mcu_slot

        batches_out.append((
            orig_idxs_used,
            GpuMultiRoiBatch(
                d_out_rgbs=d_out_rgbs,
                d_roi_rgb_off=d_roi_rgb_off,
                d_roi_rw=d_roi_rw,
                d_roi_rh=d_roi_rh,
                roi_rgb_off_np=roi_rgb_off_np,
                roi_rx0_np=roi_rx0_np,
                roi_ry0_np=roi_ry0_np,
                roi_rw_np=roi_rw_np,
                roi_rh_np=roi_rh_np,
                roi_ok_np=np.ones((n_rois,), dtype=bool),
                img_ok_by_orig=img_ok_by_orig,
                roi_slices_by_orig=roi_slices_by_orig,
            ),
        ))
    return batches_out, uncached


def _decode_batch_420_scaled(
    raw_items: Sequence[bytes | None],
    device: torch.device,
    scale_div: int,
    hdr_cache: dict[object, JpegHeader420 | None] | None = None,
    cache_keys: Sequence[object] | None = None,
    pin_holder: list[torch.Tensor | None] | None = None,
    return_gpu: bool = False,
    presync_cache: GpuJpegPreSyncCache | None = None,
) -> list[np.ndarray | None] | GpuRgb4Batch | None:
    n_in = len(raw_items)
    empty_ret: list[np.ndarray | None] | None = None if return_gpu else [None] * n_in
    if n_in == 0 or device.type != "cuda":
        return empty_ret
    kernels = get_gjpeg_kernels(device)
    if kernels is None:
        return empty_ret

    valid_idx: list[int] = []
    hdrs: list[JpegHeader420] = []
    for idx, raw in enumerate(raw_items):
        if not raw:
            continue
        if hdr_cache is not None and cache_keys is not None:
            ck = cache_keys[idx]
            if ck in hdr_cache:
                hdr = hdr_cache[ck]
            else:
                hdr = parse_jpeg_420(raw)
                hdr_cache[ck] = hdr
        else:
            hdr = parse_jpeg_420(raw)
        if hdr is None or len(raw) <= hdr.ecs_offset:
            continue
        valid_idx.append(idx)
        hdrs.append(hdr)

    n_b = len(valid_idx)
    if n_b == 0:
        return empty_ret

    raw_offs = np.zeros(n_b, dtype=np.int64)
    raw_lens = np.zeros(n_b, dtype=np.int32)
    dst_offs = np.zeros(n_b, dtype=np.int64)
    tot_raw = 0
    tot_dst = 0
    for i, (idx, hdr) in enumerate(zip(valid_idx, hdrs)):
        raw = raw_items[idx]
        assert raw is not None
        rlen = len(raw) - hdr.ecs_offset
        raw_offs[i] = tot_raw
        raw_lens[i] = rlen
        tot_raw += rlen
        dst_offs[i] = tot_dst
        tot_dst += ((rlen + 32 + 15) // 16) * 16

    d_raw = _pack_raw_to_gpu(raw_items, valid_idx, hdrs, raw_offs, raw_lens, tot_raw, device, pin_holder)
    d_dst = torch.empty(tot_dst, device=device, dtype=torch.uint8)
    d_raw_offs = torch.from_numpy(raw_offs).to(device, non_blocking=True)
    d_raw_lens = torch.from_numpy(raw_lens).to(device, non_blocking=True)
    d_dst_offs = torch.from_numpy(dst_offs).to(device, non_blocking=True)
    d_out_nbytes = torch.zeros(n_b, device=device, dtype=torch.int32)
    d_err = torch.zeros(n_b, device=device, dtype=torch.int32)

    _gpu_unstuff_batch(
        kernels, d_raw, d_dst, raw_offs, raw_lens, dst_offs,
        d_raw_offs, d_raw_lens, d_dst_offs, d_out_nbytes, d_err, device,
    )
    del d_raw

    out_nbytes_np = d_out_nbytes.cpu().numpy()
    nbits_np = (out_nbytes_np.astype(np.uint64) * 8).astype(np.uint32)
    nsub_np = ((nbits_np.astype(np.int64) + 4095) // 4096).astype(np.int32)
    sub0_np = np.zeros(n_b, dtype=np.int32)
    if n_b > 1:
        np.cumsum(nsub_np[:-1], out=sub0_np[1:])
    tot_sub = int(sub0_np[-1] + nsub_np[-1]) if n_b > 0 else 0
    if tot_sub <= 0:
        return empty_ret

    n_blks_per_img = (nsub_np + 255) // 256
    n_grid = int(n_blks_per_img.sum())
    blk_img_np = np.repeat(np.arange(n_b, dtype=np.int32), n_blks_per_img)
    blk_sub_np = np.empty(n_grid, dtype=np.int32)
    pos_b = 0
    for nb_i in n_blks_per_img:
        nb_int = int(nb_i)
        blk_sub_np[pos_b : pos_b + nb_int] = np.arange(0, nb_int * 256, 256, dtype=np.int32)
        pos_b += nb_int

    tabs_bytes = b"".join(h.tabs_bytes for h in hdrs)
    d_tabs = torch.from_numpy(np.frombuffer(tabs_bytes, dtype=np.uint8).copy()).to(device, non_blocking=True)
    qt_all = np.concatenate([h.qt_f32.reshape(-1) for h in hdrs], axis=0)
    d_qt = torch.from_numpy(qt_all).to(device, non_blocking=True)

    d_blk_img = torch.from_numpy(blk_img_np).to(device, non_blocking=True)
    d_blk_sub = torch.from_numpy(blk_sub_np).to(device, non_blocking=True)
    d_sub0 = torch.from_numpy(sub0_np).to(device, non_blocking=True)
    d_nsub = torch.from_numpy(nsub_np).to(device, non_blocking=True)
    d_nbits = torch.from_numpy(nbits_np.view(np.int32)).to(device, non_blocking=True)

    d_ent = torch.empty((tot_sub, 3), device=device, dtype=torch.int32)
    d_ext = torch.empty((tot_sub, 3), device=device, dtype=torch.int32)
    d_cnt = torch.empty((tot_sub,), device=device, dtype=torch.int32)
    d_base = torch.empty((tot_sub,), device=device, dtype=torch.int64)
    d_active = torch.empty((tot_sub,), device=device, dtype=torch.uint8)
    d_changed = torch.zeros((1,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_init_batch_420"],
        (n_grid, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_blk_img.data_ptr()),
            ctypes.c_void_p(d_blk_sub.data_ptr()),
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_ent.data_ptr()),
            ctypes.c_void_p(d_active.data_ptr()),
        ),
        device,
    )

    converged = False
    _sync_chk = (5, 7, 9, 12, 16, 22, 31)
    for it in range(32):
        if it in _sync_chk:
            d_changed.zero_()
        launch_kernel(
            kernels["k_sync_batch_420"],
            (n_grid, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_dst.data_ptr()),
                ctypes.c_void_p(d_dst_offs.data_ptr()),
                ctypes.c_void_p(d_nbits.data_ptr()),
                ctypes.c_void_p(d_tabs.data_ptr()),
                ctypes.c_void_p(d_blk_img.data_ptr()),
                ctypes.c_void_p(d_blk_sub.data_ptr()),
                ctypes.c_void_p(d_sub0.data_ptr()),
                ctypes.c_void_p(d_nsub.data_ptr()),
                ctypes.c_void_p(d_ent.data_ptr()),
                ctypes.c_void_p(d_ext.data_ptr()),
                ctypes.c_void_p(d_cnt.data_ptr()),
                ctypes.c_void_p(d_active.data_ptr()),
            ),
            device,
        )
        launch_kernel(
            kernels["k_link_batch_420"],
            (n_grid, 1, 1),
            (256, 1, 1),
            (
                ctypes.c_void_p(d_blk_img.data_ptr()),
                ctypes.c_void_p(d_blk_sub.data_ptr()),
                ctypes.c_void_p(d_sub0.data_ptr()),
                ctypes.c_void_p(d_nsub.data_ptr()),
                ctypes.c_void_p(d_ent.data_ptr()),
                ctypes.c_void_p(d_ext.data_ptr()),
                ctypes.c_void_p(d_active.data_ptr()),
                ctypes.c_void_p(d_changed.data_ptr()),
            ),
            device,
        )
        if it in _sync_chk and int(d_changed.item()) == 0:
            converged = True
            break
    if not converged:
        return empty_ret

    launch_kernel(
        kernels["k_scan_cnt_batch_420"],
        (n_b, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_cnt.data_ptr()),
            ctypes.c_void_p(d_base.data_ptr()),
        ),
        device,
    )

    nblocks_np = np.array([h.nblocks for h in hdrs], dtype=np.int64)
    mcux_np = np.array([h.mcux for h in hdrs], dtype=np.int32)
    nmcu_np = np.array([h.mcux * h.mcuy for h in hdrs], dtype=np.int32)
    ws_np = np.array([(h.width + scale_div - 1) // scale_div for h in hdrs], dtype=np.int32)
    hs_np = np.array([(h.height + scale_div - 1) // scale_div for h in hdrs], dtype=np.int32)
    dcd_c0_np = np.zeros(n_b, dtype=np.int64)
    rgb_off_np = np.zeros(n_b, dtype=np.int64)
    tot_nmcu = 0
    tot_rgb = 0
    for i in range(n_b):
        dcd_c0_np[i] = tot_nmcu
        rgb_off_np[i] = tot_rgb
        tot_nmcu += int(nmcu_np[i])
        tot_rgb += ((int(ws_np[i]) * int(hs_np[i]) * 3 + 15) // 16) * 16

    is_s4 = (scale_div == 4)
    write_ac_mode = 3 if is_s4 else 2
    ac_stride = 48 if is_s4 else 6
    rgb_kernel = "k_dc_to_rgb4_batch_420" if is_s4 else "k_dc_to_rgb8_batch_420"

    d_nblocks = torch.from_numpy(nblocks_np).to(device, non_blocking=True)
    d_mcux = torch.from_numpy(mcux_np).to(device, non_blocking=True)
    d_nmcu = torch.from_numpy(nmcu_np).to(device, non_blocking=True)
    d_dcd_c0 = torch.from_numpy(dcd_c0_np).to(device, non_blocking=True)
    d_zero32 = torch.zeros((n_b,), device=device, dtype=torch.int32)
    d_zero64 = torch.zeros((n_b,), device=device, dtype=torch.int64)
    d_ac = torch.zeros((tot_nmcu * ac_stride,), device=device, dtype=torch.int16)
    d_dcd_y = torch.zeros((tot_nmcu * 4,), device=device, dtype=torch.int32)
    d_dcd_cb = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    d_dcd_cr = torch.zeros((tot_nmcu,), device=device, dtype=torch.int32)
    d_done = torch.zeros((n_b,), device=device, dtype=torch.int32)

    launch_kernel(
        kernels["k_decode_batch_420"],
        (n_grid, 1, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dst.data_ptr()),
            ctypes.c_void_p(d_dst_offs.data_ptr()),
            ctypes.c_void_p(d_nbits.data_ptr()),
            ctypes.c_void_p(d_tabs.data_ptr()),
            ctypes.c_void_p(d_blk_img.data_ptr()),
            ctypes.c_void_p(d_blk_sub.data_ptr()),
            ctypes.c_void_p(d_sub0.data_ptr()),
            ctypes.c_void_p(d_nsub.data_ptr()),
            ctypes.c_void_p(d_nblocks.data_ptr()),
            ctypes.c_void_p(d_mcux.data_ptr()),
            ctypes.c_void_p(d_zero32.data_ptr()),
            ctypes.c_void_p(d_zero32.data_ptr()),
            ctypes.c_void_p(d_zero32.data_ptr()),
            ctypes.c_void_p(d_zero32.data_ptr()),
            ctypes.c_void_p(d_zero64.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_ent.data_ptr()),
            ctypes.c_void_p(d_base.data_ptr()),
            ctypes.c_int(write_ac_mode),
            ctypes.c_void_p(d_qt.data_ptr()),
            ctypes.c_void_p(d_ac.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
            ctypes.c_void_p(d_err.data_ptr()),
            ctypes.c_void_p(d_done.data_ptr()),
        ),
        device,
    )
    del d_ext, d_cnt, d_active
    keep_presync = presync_cache is not None and cache_keys is not None and presync_cache.max_bytes > 0
    if not keep_presync:
        del d_dst, d_ent, d_base

    launch_kernel(
        kernels["k_scan_dc_batch_3comp"],
        (3, n_b, 1),
        (256, 1, 1),
        (
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_nmcu.data_ptr()),
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
        ),
        device,
    )

    d_out_rgb = torch.empty((tot_rgb,), device=device, dtype=torch.uint8)
    d_ws = torch.from_numpy(ws_np).to(device, non_blocking=True)
    d_hs = torch.from_numpy(hs_np).to(device, non_blocking=True)
    d_rgb_off = torch.from_numpy(rgb_off_np).to(device, non_blocking=True)
    max_ws = int(ws_np.max())
    max_hs = int(hs_np.max())

    launch_kernel(
        kernels[rgb_kernel],
        ((max_ws + 15) // 16, (max_hs + 15) // 16, n_b),
        (16, 16, 1),
        (
            ctypes.c_void_p(d_dcd_y.data_ptr()),
            ctypes.c_void_p(d_dcd_cb.data_ptr()),
            ctypes.c_void_p(d_dcd_cr.data_ptr()),
            ctypes.c_void_p(d_ac.data_ptr()),
            ctypes.c_void_p(d_qt.data_ptr()),
            ctypes.c_void_p(d_dcd_c0.data_ptr()),
            ctypes.c_void_p(d_mcux.data_ptr()),
            ctypes.c_void_p(d_ws.data_ptr()),
            ctypes.c_void_p(d_hs.data_ptr()),
            ctypes.c_void_p(d_rgb_off.data_ptr()),
            ctypes.c_void_p(d_out_rgb.data_ptr()),
        ),
        device,
    )
    del d_ac
    if not keep_presync:
        del d_dcd_y, d_dcd_cb, d_dcd_cr

    err_np = d_err.cpu().numpy()
    done_np = d_done.cpu().numpy()

    if keep_presync and presync_cache is not None and cache_keys is not None:
        ok_key_to_local = {
            cache_keys[orig_idx]: i
            for i, orig_idx in enumerate(valid_idx)
            if int(err_np[i]) == 0 and int(done_np[i]) != 0
        }
        if ok_key_to_local:
            chunk_nbytes = (
                int(d_dst.numel())
                + int(d_ent.numel() * 4)
                + int(d_base.numel() * 8)
                + int((d_dcd_y.numel() + d_dcd_cb.numel() + d_dcd_cr.numel()) * 4)
                + int(d_tabs.numel())
                + int(d_qt.numel() * 4)
            )
            if presync_cache.can_add(chunk_nbytes):
                d_W = torch.from_numpy(np.array([h.width for h in hdrs], dtype=np.int32)).to(device, non_blocking=True)
                d_H = torch.from_numpy(np.array([h.height for h in hdrs], dtype=np.int32)).to(device, non_blocking=True)
                presync_cache.add_chunk(
                    GpuJpegPreSyncChunk(
                        d_dst=d_dst,
                        d_dst_offs=d_dst_offs,
                        d_nbits=d_nbits,
                        d_tabs=d_tabs,
                        d_qt=d_qt,
                        d_sub0=d_sub0,
                        d_nsub=d_nsub,
                        d_nblocks=d_nblocks,
                        d_mcux=d_mcux,
                        d_nmcu=d_nmcu,
                        d_dcd_c0=d_dcd_c0,
                        d_W=d_W,
                        d_H=d_H,
                        d_ent=d_ent,
                        d_base=d_base,
                        d_dcd_y=d_dcd_y,
                        d_dcd_cb=d_dcd_cb,
                        d_dcd_cr=d_dcd_cr,
                        d_err=d_err,
                        hdrs=hdrs,
                        nsub_np=nsub_np,
                        nmcu_np=nmcu_np,
                        tot_nmcu=tot_nmcu,
                        max_nmcu=int(nmcu_np.max()),
                        n_b=n_b,
                        nbytes=chunk_nbytes,
                    ),
                    ok_key_to_local,
                )

    if return_gpu:
        ok_map = {
            orig_idx: i
            for i, orig_idx in enumerate(valid_idx)
            if int(err_np[i]) == 0 and int(done_np[i]) != 0
        }
        return GpuRgb4Batch(
            d_out_rgb4=d_out_rgb,
            rgb_off_np=rgb_off_np,
            w4_np=ws_np,
            h4_np=hs_np,
            orig_idx_to_slot=ok_map,
        )

    h_rgb = d_out_rgb.cpu().numpy()
    results: list[np.ndarray | None] = [None] * n_in
    for i, orig_idx in enumerate(valid_idx):
        if int(err_np[i]) != 0 or int(done_np[i]) == 0:
            continue
        o = int(rgb_off_np[i])
        ws, hs = int(ws_np[i]), int(hs_np[i])
        results[orig_idx] = h_rgb[o : o + ws * hs * 3].reshape(hs, ws, 3)
    return results


def decode_batch_420_gpu_rgb8(
    raw_items: Sequence[bytes | None],
    device: torch.device,
    hdr_cache: dict[object, JpegHeader420 | None] | None = None,
    cache_keys: Sequence[object] | None = None,
    pin_holder: list[torch.Tensor | None] | None = None,
    return_gpu: bool = False,
    presync_cache: GpuJpegPreSyncCache | None = None,
) -> list[np.ndarray | None] | GpuRgb4Batch | None:
    """Batch-decode baseline 4:2:0 JPEGs at exact 1/8 scale (Y DC + Cb/Cr exact 2x2 IDCT!) on GPU.

    When `presync_cache` is provided, retains unstuffed bitstream + self-sync + prefix-summed DC in VRAM
    for zero-redundancy Tier0b ROI decoding.
    When `return_gpu=True`, returns a `GpuRgb4Batch` directly in VRAM (zero D2H->H2D roundtrip).
    """
    return _decode_batch_420_scaled(
        raw_items, device, scale_div=8, hdr_cache=hdr_cache,
        cache_keys=cache_keys, pin_holder=pin_holder,
        return_gpu=return_gpu, presync_cache=presync_cache,
    )


def decode_batch_420_gpu_rgb4(
    raw_items: Sequence[bytes | None],
    device: torch.device,
    hdr_cache: dict[object, JpegHeader420 | None] | None = None,
    cache_keys: Sequence[object] | None = None,
    pin_holder: list[torch.Tensor | None] | None = None,
    return_gpu: bool = False,
) -> list[np.ndarray | None] | GpuRgb4Batch | None:
    """Batch-decode baseline 4:2:0 JPEGs at exact 1/4 scale (Y 2x2 IDCT + Cb/Cr 4x4 IDCT) on GPU.

    Matches `cv2.imdecode(..., cv2.IMREAD_REDUCED_COLOR_4)` (`w4=(W+3)//4, h4=(H+3)//4`).
    When `return_gpu=True`, returns a `GpuRgb4Batch` with decoded RGB tensors resident in VRAM
    (zero D2H and zero H2D back into DINOv2 / Tier2!).
    """
    return _decode_batch_420_scaled(
        raw_items, device, scale_div=4, hdr_cache=hdr_cache,
        cache_keys=cache_keys, pin_holder=pin_holder, return_gpu=return_gpu,
    )


def _read_jpeg_bytes_if_jpg(path: str) -> bytes | None:
    lo = path.lower()
    if not (lo.endswith(".jpg") or lo.endswith(".jpeg")):
        return None
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _read_jpeg_bytes_cached_or_disk(path: str) -> bytes | None:
    cached = get_raw_jpeg_bytes(path)
    if cached is not None:
        return cached
    return _read_jpeg_bytes_if_jpg(path)


def decode_paths_420_gpu_rgb4(
    paths: Sequence[str],
    device: torch.device,
    pool=None,
    hdr_cache: dict[object, JpegHeader420 | None] | None = None,
    pin_holder: list[torch.Tensor | None] | None = None,
    return_gpu: bool = False,
) -> list[np.ndarray | None] | GpuRgb4Batch | None:
    """Read raw JPEG bytes from Tier0 RAM cache or `paths` and batch-decode at 1/4 scale on GPU.

    Non-JPEG / non-4:2:0 / progressive / corrupt paths yield `None` (or missing key in `GpuRgb4Batch.orig_idx_to_slot`)
    so callers fall back seamlessly to CPU `_read_reduced(p, 4)`.
    """
    n_in = len(paths)
    if n_in == 0 or device.type != "cuda":
        return None if return_gpu else [None] * n_in
    if hdr_cache is None:
        hdr_cache = get_jpeg_hdr_cache()
    if pin_holder is None:
        pin_holder = get_pin_holder()
    if pool is not None:
        raw_items = list(pool.map(_read_jpeg_bytes_cached_or_disk, paths))
    else:
        raw_items = [_read_jpeg_bytes_cached_or_disk(p) for p in paths]
    return decode_batch_420_gpu_rgb4(
        raw_items, device, hdr_cache=hdr_cache, cache_keys=paths,
        pin_holder=pin_holder, return_gpu=return_gpu,
    )
