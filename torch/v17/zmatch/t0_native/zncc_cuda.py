"""Fused CUDA kernels for Tier0a ZNCC unfold+normalize+fp16 (2D GEMM layout) and amax+pool5x5+topk4."""
from __future__ import annotations

import ctypes
import threading
import torch

from .nvrtc_loader import compile_kernels, launch_kernel

# Pure PTX cvt.rn.f16.f32 / cvt.f32.f16 instructions work on all sm_70+ without <cuda_fp16.h>.
_ZNCC_CUDA_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ u16 f32_to_f16(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float f16_to_f32(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Fused unfold(kk=14, stride) + separate RGB/HP mean-subtract + L2-normalize(clamp>=1e-3) + FP16 cast.
// Directly writes 2D GEMM layout [4*kk*kk, bs * L] so torch.mm(tb_cur, patches_2d) hits peak cublasGemmEx!
// sub_im4: [bs, 4, H_sub, W] float32 contiguous.
// out:     [4*kk*kk, bs * L] float16 contiguous (L = sh_sub * gw).
extern "C" __global__ void fused_unfold_norm_fp16_2d(
    const float* __restrict__ sub_im4,
    u16* __restrict__ out,
    int bs,
    int H_sub,
    int W,
    int sh_sub,
    int gw,
    int stride,
    int kk
) {
    int L = sh_sub * gw;
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (l >= L || b >= bs) return;

    int gy = l / gw;
    int gx = l - gy * gw;
    int y0 = gy * stride;
    int x0 = gx * stride;
    int kk2 = kk * kk;
    int n_raw = 3 * kk2;
    int HW = H_sub * W;
    size_t col_stride = (size_t)bs * L;
    const float* im_b = sub_im4 + (size_t)b * (4 * HW);
    u16* out_col = out + (size_t)b * L + l;

    // 1) Raw RGB (3 channels) mean
    float sum_r = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const float* ch = im_b + c * HW + y0 * W + x0;
        for (int dy = 0; dy < kk; ++dy) {
            const float* row = ch + dy * W;
            for (int dx = 0; dx < kk; ++dx) {
                sum_r += row[dx];
            }
        }
    }
    float mean_r = sum_r / (float)n_raw;

    // 2) Raw RGB norm
    float sq_r = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const float* ch = im_b + c * HW + y0 * W + x0;
        for (int dy = 0; dy < kk; ++dy) {
            const float* row = ch + dy * W;
            for (int dx = 0; dx < kk; ++dx) {
                float d = row[dx] - mean_r;
                sq_r += d * d;
            }
        }
    }
    float norm_r = sqrtf(sq_r);
    if (norm_r < 1e-3f) norm_r = 1e-3f;

    // 3) Write normalized raw RGB FP16 (exact IEEE division matching PyTorch div_)
    int d_idx = 0;
    for (int c = 0; c < 3; ++c) {
        const float* ch = im_b + c * HW + y0 * W + x0;
        for (int dy = 0; dy < kk; ++dy) {
            const float* row = ch + dy * W;
            for (int dx = 0; dx < kk; ++dx) {
                out_col[(size_t)d_idx * col_stride] = f32_to_f16((row[dx] - mean_r) / norm_r);
                ++d_idx;
            }
        }
    }

    // 4) HP channel (channel 3)
    const float* ch3 = im_b + 3 * HW + y0 * W + x0;
    float sum_h = 0.0f;
    for (int dy = 0; dy < kk; ++dy) {
        const float* row = ch3 + dy * W;
        for (int dx = 0; dx < kk; ++dx) {
            sum_h += row[dx];
        }
    }
    float mean_h = sum_h / (float)kk2;

    float sq_h = 0.0f;
    for (int dy = 0; dy < kk; ++dy) {
        const float* row = ch3 + dy * W;
        for (int dx = 0; dx < kk; ++dx) {
            float d = row[dx] - mean_h;
            sq_h += d * d;
        }
    }
    float norm_h = sqrtf(sq_h);
    if (norm_h < 1e-3f) norm_h = 1e-3f;

    for (int dy = 0; dy < kk; ++dy) {
        const float* row = ch3 + dy * W;
        for (int dx = 0; dx < kk; ++dx) {
            out_col[(size_t)d_idx * col_stride] = f32_to_f16((row[dx] - mean_h) / norm_h);
            ++d_idx;
        }
    }
}

__device__ __forceinline__ void insert_top4(
    float val, int loc, int vw, int pcell,
    float* tv, int* tl, int* tw, int* tp
) {
    if (val < tv[3] || (val == tv[3] && pcell <= tp[3])) return;
    int pos = 3;
    while (pos > 0 && (val > tv[pos - 1] || (val == tv[pos - 1] && pcell > tp[pos - 1]))) {
        tv[pos] = tv[pos - 1];
        tl[pos] = tl[pos - 1];
        tw[pos] = tw[pos - 1];
        tp[pos] = tp[pos - 1];
        --pos;
    }
    tv[pos] = val;
    tl[pos] = loc;
    tw[pos] = vw;
    tp[pos] = pcell;
}

// Fused amax(dim=view) + max_pool2d(5x5, stride=4, pad=2) + topk(tk<=4) + angle + coords.
// Reads sim directly in 2D GEMM output layout [n_q, nv, bs, L] (contiguous!)
// and writes out_v/cx/cy/ang directly in [bs, n_q, tk] layout!
extern "C" __global__ void fused_amax_pool5x5_topk4_2d(
    const u16* __restrict__ sim,
    const float* __restrict__ ang_cur,
    float* __restrict__ out_v,
    float* __restrict__ out_cx,
    float* __restrict__ out_cy,
    float* __restrict__ out_ang,
    int bs,
    int n_q,
    int nv,
    int sh_sub,
    int gw,
    int gy0,
    int stride,
    int kk,
    float sx_img,
    float sy_img,
    int use_pool,
    int tk
) {
    int b = blockIdx.y;
    int q = blockIdx.x;
    if (b >= bs || q >= n_q) return;
    int tid = threadIdx.x;
    int L = sh_sub * gw;
    size_t v_stride = (size_t)bs * L;
    // Pointer to sim[q, 0, b, 0]
    const u16* sim_qb = sim + ((size_t)q * nv) * v_stride + (size_t)b * L;

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int tl[4] = {0, 0, 0, 0};
    int tw[4] = {0, 0, 0, 0};
    int tp[4] = {-1, -1, -1, -1};

    if (use_pool) {
        int ph = (sh_sub - 1) / 4 + 1;
        int pw = (gw - 1) / 4 + 1;
        int n_cells = ph * pw;
        for (int pc = tid; pc < n_cells; pc += blockDim.x) {
            int py = pc / pw;
            int px = pc - py * pw;
            int y_lo = py * 4 - 2;
            int y_hi = y_lo + 5;
            if (y_lo < 0) y_lo = 0;
            if (y_hi > sh_sub) y_hi = sh_sub;
            int x_lo = px * 4 - 2;
            int x_hi = x_lo + 5;
            if (x_lo < 0) x_lo = 0;
            if (x_hi > gw) x_hi = gw;

            float best_val = -1e30f;
            int best_loc = y_lo * gw + x_lo;
            int best_vw = 0;
            for (int y = y_lo; y < y_hi; ++y) {
                int base_l = y * gw;
                for (int x = x_lo; x < x_hi; ++x) {
                    int loc = base_l + x;
                    float vmax = f16_to_f32(sim_qb[loc]);
                    int vw = 0;
                    for (int v = 1; v < nv; ++v) {
                        float val = f16_to_f32(sim_qb[(size_t)v * v_stride + loc]);
                        if (val > vmax) {
                            vmax = val;
                            vw = v;
                        }
                    }
                    if (vmax > best_val) {
                        best_val = vmax;
                        best_loc = loc;
                        best_vw = vw;
                    }
                }
            }
            insert_top4(best_val, best_loc, best_vw, pc, tv, tl, tw, tp);
        }
    } else {
        for (int loc = tid; loc < L; loc += blockDim.x) {
            float vmax = f16_to_f32(sim_qb[loc]);
            int vw = 0;
            for (int v = 1; v < nv; ++v) {
                float val = f16_to_f32(sim_qb[(size_t)v * v_stride + loc]);
                if (val > vmax) {
                    vmax = val;
                    vw = v;
                }
            }
            insert_top4(vmax, loc, vw, loc, tv, tl, tw, tp);
        }
    }

    __shared__ float s_v[128 * 4];
    __shared__ int s_l[128 * 4];
    __shared__ int s_w[128 * 4];
    __shared__ int s_p[128 * 4];
    for (int k = 0; k < 4; ++k) {
        s_v[tid * 4 + k] = tv[k];
        s_l[tid * 4 + k] = tl[k];
        s_w[tid * 4 + k] = tw[k];
        s_p[tid * 4 + k] = tp[k];
    }
    __syncthreads();

    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            int o = tid + step;
            for (int k = 0; k < 4; ++k) {
                insert_top4(
                    s_v[o * 4 + k], s_l[o * 4 + k], s_w[o * 4 + k], s_p[o * 4 + k],
                    tv, tl, tw, tp
                );
            }
            for (int k = 0; k < 4; ++k) {
                s_v[tid * 4 + k] = tv[k];
                s_l[tid * 4 + k] = tl[k];
                s_w[tid * 4 + k] = tw[k];
                s_p[tid * 4 + k] = tp[k];
            }
        }
        __syncthreads();
    }

    if (tid < tk) {
        int loc = s_l[tid];
        int py_i = loc / gw;
        int px_i = loc - py_i * gw;
        float py_c = (float)(py_i + gy0) * (float)stride + 1.0f + 0.5f * (float)kk;
        float px_c = (float)px_i * (float)stride + 1.0f + 0.5f * (float)kk;
        int out_idx = (b * n_q + q) * tk + tid;
        out_v[out_idx] = s_v[tid];
        out_cx[out_idx] = px_c * sx_img;
        out_cy[out_idx] = py_c * sy_img;
        out_ang[out_idx] = ang_cur[s_w[tid]];
    }
}
"""

_KERNEL_NAMES = ("fused_unfold_norm_fp16_2d", "fused_amax_pool5x5_topk4_2d")


def get_zncc_kernels(device: torch.device) -> dict[str, ctypes.c_void_p] | None:
    try:
        return compile_kernels("zncc_fused_2d_v2", _ZNCC_CUDA_SRC, _KERNEL_NAMES, device)
    except Exception:
        return None


def warmup_zncc_kernels_async(device: torch.device) -> None:
    if device.type != "cuda":
        return

    def _bg() -> None:
        try:
            get_zncc_kernels(device)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


def fused_unfold_norm_fp16_2d(
    sub_im4: torch.Tensor,
    kk: int,
    stride: int,
    sh_sub: int,
    gw: int,
) -> torch.Tensor | None:
    dev = sub_im4.device
    kernels = get_zncc_kernels(dev)
    if kernels is None:
        return None
    sub_c = sub_im4.contiguous()
    bs, _, h_sub, w_sub = sub_c.shape
    l_cnt = sh_sub * gw
    out = torch.empty((4 * kk * kk, bs * l_cnt), device=dev, dtype=torch.float16)
    tpb = 128
    grid = ((l_cnt + tpb - 1) // tpb, bs, 1)
    args = (
        ctypes.c_void_p(sub_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(bs),
        ctypes.c_int(h_sub),
        ctypes.c_int(w_sub),
        ctypes.c_int(sh_sub),
        ctypes.c_int(gw),
        ctypes.c_int(stride),
        ctypes.c_int(kk),
    )
    launch_kernel(kernels["fused_unfold_norm_fp16_2d"], grid, (tpb, 1, 1), args, dev)
    return out


def fused_amax_pool5x5_topk4_2d(
    sim_2d: torch.Tensor,
    ang_cur: torch.Tensor,
    bs: int,
    n_q: int,
    nv_cur: int,
    sh_sub: int,
    gw: int,
    gy0: int,
    stride: int,
    kk: int,
    sx_img: float,
    sy_img: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    dev = sim_2d.device
    kernels = get_zncc_kernels(dev)
    if kernels is None:
        return None
    l_cnt = sh_sub * gw
    use_pool = 1 if (sh_sub >= 3 and gw >= 3) else 0
    if use_pool:
        n_cells = ((sh_sub - 1) // 4 + 1) * ((gw - 1) // 4 + 1)
        tk = min(4, n_cells)
    else:
        tk = min(4, l_cnt)
    out_v = torch.empty((bs, n_q, tk), device=dev, dtype=torch.float32)
    out_cx = torch.empty((bs, n_q, tk), device=dev, dtype=torch.float32)
    out_cy = torch.empty((bs, n_q, tk), device=dev, dtype=torch.float32)
    out_ang = torch.empty((bs, n_q, tk), device=dev, dtype=torch.float32)
    ang_c = ang_cur.contiguous()
    tpb = 128
    args = (
        ctypes.c_void_p(sim_2d.data_ptr()),
        ctypes.c_void_p(ang_c.data_ptr()),
        ctypes.c_void_p(out_v.data_ptr()),
        ctypes.c_void_p(out_cx.data_ptr()),
        ctypes.c_void_p(out_cy.data_ptr()),
        ctypes.c_void_p(out_ang.data_ptr()),
        ctypes.c_int(bs),
        ctypes.c_int(n_q),
        ctypes.c_int(nv_cur),
        ctypes.c_int(sh_sub),
        ctypes.c_int(gw),
        ctypes.c_int(gy0),
        ctypes.c_int(stride),
        ctypes.c_int(kk),
        ctypes.c_float(sx_img),
        ctypes.c_float(sy_img),
        ctypes.c_int(use_pool),
        ctypes.c_int(tk),
    )
    launch_kernel(kernels["fused_amax_pool5x5_topk4_2d"], (n_q, bs, 1), (tpb, 1, 1), args, dev)
    return out_v, out_cx, out_cy, out_ang, tk
