"""Half precision NHWC inference with direct WMMA TensorCore 3x3 conv and cuBLAS fallback."""
import ctypes
import os

import torch
import torch.nn.functional as F

from .gpu_cache import is_high_vram
from .nvrtc_loader import compile_kernels, launch_kernel

_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;

__device__ __forceinline__ u16 f2h(float f) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float h2f(u16 h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ u32 pack_h2(float a, float b) {
    return (u32)f2h(a) | ((u32)f2h(b) << 16);
}

__device__ __forceinline__ void mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

extern "C" __global__ void k_im2col3x3_nhwc_v4_fp16(
    uint4* __restrict__ out_col,
    const uint4* __restrict__ x_nhwc,
    i32 B, i32 H, i32 W, i32 Ho, i32 Wo, i32 Cin8, i32 stride
) {
    i32 tid = threadIdx.x;
    i32 c8 = tid % Cin8;
    i32 p_off = tid / Cin8;
    i32 pix = blockIdx.x * (blockDim.x / Cin8) + p_off;
    i32 n_pix = Ho * Wo;
    if (pix >= n_pix) return;
    i32 b = blockIdx.y;
    i32 oy = pix / Wo;
    i32 ox = pix - oy * Wo;
    i32 iy0 = oy * stride - 1;
    i32 ix0 = ox * stride - 1;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    size_t x_b = (size_t)b * (size_t)H * (size_t)W * (size_t)Cin8 + (size_t)c8;
    size_t o_base = ((size_t)b * (size_t)n_pix + (size_t)pix) * (size_t)(9 * Cin8) + (size_t)c8;

    #pragma unroll
    for (i32 ky = 0; ky < 3; ++ky) {
        i32 iy = iy0 + ky;
        bool y_ok = (iy >= 0 && iy < H);
        size_t row_off = x_b + (size_t)iy * (size_t)W * (size_t)Cin8;
        #pragma unroll
        for (i32 kx = 0; kx < 3; ++kx) {
            i32 ix = ix0 + kx;
            uint4 val = (y_ok && ix >= 0 && ix < W) ? x_nhwc[row_off + (size_t)ix * (size_t)Cin8] : zero4;
            out_col[o_base + (size_t)((ky * 3 + kx) * Cin8)] = val;
        }
    }
}

extern "C" __global__ void k_maxpool2x2_nhwc_v4_fp16(
    uint4 *out, const uint4 *x, int H, int W, int C8
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = (H/2)*(W/2)*C8;
    if (i >= n) return;
    int p = i / C8;
    int y = p / (W/2), col = p % (W/2);
    int row = W*C8;
    x += (blockIdx.y*H+2*y)*row + 2*col*C8 + i%C8;
    union Vec { uint4 vec; short h[8]; };
    Vec a, b, c, d;
    a.vec=x[0]; b.vec=x[C8]; c.vec=x[row]; d.vec=x[row+C8];
    #pragma unroll
    for (int j=0; j<8; ++j)
        a.h[j] = max(0, max(max(a.h[j], b.h[j]), max(c.h[j], d.h[j])));
    out[blockIdx.y*n+i] = a.vec;
}

extern "C" __global__ void k_conv3x3_wmma_nhwc_fp16(
    u32* __restrict__ out_u32,
    const u32* __restrict__ x_u32,
    const uint2* __restrict__ w_u2,
    const u16* __restrict__ bias_h,
    const float* __restrict__ bn_scale_f32,
    const float* __restrict__ bn_bias_f32,
    i32 B, i32 H, i32 W, i32 Ho, i32 Wo,
    i32 Cin, i32 Cout, i32 pad, i32 act_mode, i32 pool2x2
) {
    i32 tx_cnt = (Wo + 7) >> 3;
    i32 tile_id = blockIdx.x;
    i32 ty = tile_id / tx_cnt;
    i32 tx = tile_id - ty * tx_cnt;
    i32 oc_blk = blockIdx.y * 64;
    i32 b = blockIdx.z;

    i32 tid = threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 grp = lane >> 2;
    i32 th = lane & 3;

    i32 wy0 = (warp >> 1) * 4;
    i32 wx0 = (warp & 1) * 4;
    i32 oy_blk = ty * 8;
    i32 ox_blk = tx * 8;
    i32 iy_blk = oy_blk - pad;
    i32 ix_blk = ox_blk - pad;

    __shared__ u32 smem_x[100 * 16];

    float acc[8][4];
    #pragma unroll
    for (i32 n = 0; n < 8; ++n) {
        acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
    }

    i32 lpy0 = wy0 + ((grp >= 4) ? 2 : 0);
    i32 lpy1 = lpy0 + 1;
    i32 lpx  = wx0 + (grp & 3);

    i32 Cin2 = Cin >> 1;
    size_t x_b_off = (size_t)b * (size_t)H * (size_t)W * (size_t)Cin2;

    for (i32 ic = 0; ic < Cin; ic += 32) {
        i32 ic2 = ic >> 1;
        i32 ic_rem2 = min(16, Cin2 - ic2);
        for (i32 idx = tid; idx < 400; idx += 128) {
            i32 p = idx >> 2;
            i32 c4 = (idx & 3) * 4;
            i32 sy = p / 10;
            i32 sx = p - sy * 10;
            i32 gy = iy_blk + sy;
            i32 gx = ix_blk + sx;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gy >= 0 && gy < H && gx >= 0 && gx < W && c4 < ic_rem2) {
                size_t goff = x_b_off + ((size_t)gy * (size_t)W + (size_t)gx) * (size_t)Cin2 + (size_t)(ic2 + c4);
                v = *reinterpret_cast<const uint4*>(x_u32 + goff);
            }
            *reinterpret_cast<uint4*>(smem_x + p * 16 + c4) = v;
        }
        __syncthreads();

        i32 n_k16 = (ic + 16 < Cin) ? 2 : 1;
        for (i32 kh = 0; kh < n_k16; ++kh) {
            i32 kblk = (ic >> 4) + kh;
            i32 koff = kh * 8;
            size_t w_k_base = (size_t)kblk * 9 * (size_t)Cout * 4;

            #pragma unroll
            for (i32 ky = 0; ky < 3; ++ky) {
                i32 r0_y = lpy0 + ky;
                i32 r1_y = lpy1 + ky;
                #pragma unroll
                for (i32 kx = 0; kx < 3; ++kx) {
                    i32 p0 = r0_y * 10 + (lpx + kx);
                    i32 p1 = r1_y * 10 + (lpx + kx);
                    u32 a0 = smem_x[p0 * 16 + koff + th];
                    u32 a1 = smem_x[p1 * 16 + koff + th];
                    u32 a2 = smem_x[p0 * 16 + koff + th + 4];
                    u32 a3 = smem_x[p1 * 16 + koff + th + 4];

                    size_t w_tap_base = w_k_base + ((size_t)(ky * 3 + kx) * (size_t)Cout + (size_t)(oc_blk + grp)) * 4 + (size_t)th;
                    #pragma unroll
                    for (i32 n = 0; n < 8; ++n) {
                        uint2 b01 = w_u2[w_tap_base + (size_t)(n * 8) * 4];
                        mma_m16n8k16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b01.x, b01.y);
                    }
                }
            }
        }
        __syncthreads();
    }

    i32 Cout2 = Cout >> 1;
    i32 oy0 = oy_blk + lpy0;
    i32 oy1 = oy_blk + lpy1;
    i32 ox  = ox_blk + lpx;

    if (pool2x2) {
        i32 pH = Ho >> 1;
        i32 pW = Wo >> 1;
        i32 py_out = oy0 >> 1;
        i32 px_out = ox >> 1;
        bool write_ok = ((lane & 4) == 0) && (py_out < pH) && (px_out < pW);
        size_t o_base = (((size_t)b * (size_t)pH + (size_t)py_out) * (size_t)pW + (size_t)px_out) * (size_t)Cout2 + (size_t)((oc_blk >> 1) + th);
        #pragma unroll
        for (i32 n = 0; n < 8; ++n) {
            i32 oc0 = oc_blk + n * 8 + th * 2;
            float b0_v = bias_h ? h2f(bias_h[oc0]) : 0.0f;
            float b1_v = bias_h ? h2f(bias_h[oc0 + 1]) : 0.0f;
            float v0 = fmaxf(0.0f, fmaxf(h2f(f2h(acc[n][0] + b0_v)), h2f(f2h(acc[n][2] + b0_v))));
            float v1 = fmaxf(0.0f, fmaxf(h2f(f2h(acc[n][1] + b1_v)), h2f(f2h(acc[n][3] + b1_v))));
            v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
            v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
            if (write_ok) {
                out_u32[o_base + (size_t)(n * 4)] = pack_h2(v0, v1);
            }
        }
    } else {
        bool ok0 = (oy0 < Ho) && (ox < Wo);
        bool ok1 = (oy1 < Ho) && (ox < Wo);
        size_t o0_base = (((size_t)b * (size_t)Ho + (size_t)oy0) * (size_t)Wo + (size_t)ox) * (size_t)Cout2 + (size_t)((oc_blk >> 1) + th);
        size_t o1_base = (((size_t)b * (size_t)Ho + (size_t)oy1) * (size_t)Wo + (size_t)ox) * (size_t)Cout2 + (size_t)((oc_blk >> 1) + th);
        #pragma unroll
        for (i32 n = 0; n < 8; ++n) {
            i32 oc0 = oc_blk + n * 8 + th * 2;
            float s0 = bn_scale_f32 ? bn_scale_f32[oc0] : 1.0f;
            float s1 = bn_scale_f32 ? bn_scale_f32[oc0 + 1] : 1.0f;
            float b0_v = bn_bias_f32 ? bn_bias_f32[oc0] : (bias_h ? h2f(bias_h[oc0]) : 0.0f);
            float b1_v = bn_bias_f32 ? bn_bias_f32[oc0 + 1] : (bias_h ? h2f(bias_h[oc0 + 1]) : 0.0f);
            float a0 = bn_scale_f32 ? h2f(f2h(acc[n][0])) : acc[n][0];
            float a1 = bn_scale_f32 ? h2f(f2h(acc[n][1])) : acc[n][1];
            float a2 = bn_scale_f32 ? h2f(f2h(acc[n][2])) : acc[n][2];
            float a3 = bn_scale_f32 ? h2f(f2h(acc[n][3])) : acc[n][3];
            float d0 = a0 * s0 + b0_v;
            float d1 = a1 * s1 + b1_v;
            float d2 = a2 * s0 + b0_v;
            float d3 = a3 * s1 + b1_v;
            if (act_mode == 1) {
                d0 = fmaxf(0.0f, d0); d1 = fmaxf(0.0f, d1);
                d2 = fmaxf(0.0f, d2); d3 = fmaxf(0.0f, d3);
            } else if (act_mode == 2) {
                d0 = (d0 >= 0.0f) ? d0 : 0.01f * d0;
                d1 = (d1 >= 0.0f) ? d1 : 0.01f * d1;
                d2 = (d2 >= 0.0f) ? d2 : 0.01f * d2;
                d3 = (d3 >= 0.0f) ? d3 : 0.01f * d3;
            }
            if (ok0) out_u32[o0_base + (size_t)(n * 4)] = pack_h2(d0, d1);
            if (ok1) out_u32[o1_base + (size_t)(n * 4)] = pack_h2(d2, d3);
        }
    }
}
"""

_CONV = "k_im2col3x3_nhwc_v4_fp16"
_POOL = "k_maxpool2x2_nhwc_v4_fp16"
_WMMA = "k_conv3x3_wmma_nhwc_fp16"


def get_nhwc_kernels(device):
    return compile_kernels("conv3x3_nhwc", _SRC, [_CONV, _POOL, _WMMA], device=device)


def _launch(name, out, x, blocks, threads, *args):
    fn = get_nhwc_kernels(x.device)[name]
    launch_kernel(fn, (blocks, x.size(0), 1), (threads, 1, 1),
                  (ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(x.data_ptr()),
                   *map(ctypes.c_int, args)), x.device)


def maxpool_relu_nhwc(x):
    b, h, w, c = x.shape
    out = x.new_empty((b, h//2, w//2, c))
    _launch(_POOL, out, x, (out.numel()//b//8+255)//256, 256, h, w, c//8)
    return out


def pack_wmma_weight(w_oihw: torch.Tensor) -> torch.Tensor:
    co, ci, _, _ = w_oihw.shape
    return (
        w_oihw.detach()
        .reshape(co, ci // 16, 2, 4, 2, 9)
        .permute(1, 5, 0, 3, 2, 4)
        .reshape(ci // 16, 9, co, 16)
        .contiguous()
    )


def conv3x3_wmma_nhwc(
    x_nhwc: torch.Tensor,
    w_packed: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    bn_scale: torch.Tensor | None = None,
    bn_bias: torch.Tensor | None = None,
    pad: int = 1,
    act: int = 1,
    pool: bool = False,
) -> torch.Tensor:
    b, h, w, ci = x_nhwc.shape
    co = int(w_packed.shape[2])
    ho = h if pad == 1 else (h - 2)
    wo = w if pad == 1 else (w - 2)
    out_shape = (b, ho // 2, wo // 2, co) if pool else (b, ho, wo, co)
    out = x_nhwc.new_empty(out_shape)
    if b == 0 or ho <= 0 or wo <= 0:
        return out
    fn = get_nhwc_kernels(x_nhwc.device)[_WMMA]
    tx_cnt = (wo + 7) // 8
    ty_cnt = (ho + 7) // 8
    tiles = tx_cnt * ty_cnt
    co_blks = co // 64
    b_ptr = ctypes.c_void_p(bias.data_ptr() if bias is not None else 0)
    bs_ptr = ctypes.c_void_p(bn_scale.data_ptr() if bn_scale is not None else 0)
    bb_ptr = ctypes.c_void_p(bn_bias.data_ptr() if bn_bias is not None else 0)
    w_ptr = ctypes.c_void_p(w_packed.data_ptr())
    max_b = 32768
    if b <= max_b:
        launch_kernel(
            fn, (tiles, co_blks, b), (128, 1, 1),
            (
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(x_nhwc.data_ptr()),
                w_ptr, b_ptr, bs_ptr, bb_ptr,
                ctypes.c_int(b), ctypes.c_int(h), ctypes.c_int(w),
                ctypes.c_int(ho), ctypes.c_int(wo),
                ctypes.c_int(ci), ctypes.c_int(co),
                ctypes.c_int(pad), ctypes.c_int(act), ctypes.c_int(1 if pool else 0),
            ),
            x_nhwc.device,
        )
    else:
        for s in range(0, b, max_b):
            n = min(max_b, b - s)
            launch_kernel(
                fn, (tiles, co_blks, n), (128, 1, 1),
                (
                    ctypes.c_void_p(out[s : s + n].data_ptr()),
                    ctypes.c_void_p(x_nhwc[s : s + n].data_ptr()),
                    w_ptr, b_ptr, bs_ptr, bb_ptr,
                    ctypes.c_int(n), ctypes.c_int(h), ctypes.c_int(w),
                    ctypes.c_int(ho), ctypes.c_int(wo),
                    ctypes.c_int(ci), ctypes.c_int(co),
                    ctypes.c_int(pad), ctypes.c_int(act), ctypes.c_int(1 if pool else 0),
                ),
                x_nhwc.device,
            )
    return out


def _packed_weight(conv):
    w = conv.weight
    key = (id(w), w.device, w.dtype, None if w.is_inference() else w._version)
    if getattr(conv, "_nhwc_key", None) != key:
        conv._weight_nhwc = w.detach().permute(0, 2, 3, 1).reshape(conv.out_channels, -1)
        if conv.stride == (1, 1) and (conv.in_channels % 16 == 0) and (conv.out_channels % 64 == 0):
            conv._weight_wmma = pack_wmma_weight(w)
        else:
            conv._weight_wmma = None
        conv._nhwc_key = key
    return conv._weight_nhwc


def pack_fast_weights(model):
    for conv in model.modules():
        if isinstance(conv, torch.nn.Conv2d) and conv.kernel_size == (3, 3) and conv.in_channels > 1:
            _packed_weight(conv)


def conv3x3_nhwc_cublas(x, conv, pool=False, allow_wmma=False):
    b, h, w, c = x.shape
    stride = conv.stride[0]
    weight = _packed_weight(conv)
    w_wmma = getattr(conv, "_weight_wmma", None)
    if (
        allow_wmma
        and w_wmma is not None
        and stride == 1
        and (not pool or ((h & 1) == 0 and (w & 1) == 0))
    ):
        return conv3x3_wmma_nhwc(x, w_wmma, conv.bias, pad=1, act=1, pool=pool)
    oh, ow = (h-1)//stride+1, (w-1)//stride+1
    workspace_mib = 768 if is_high_vram(x.device) else 192
    chunk = max(1, (workspace_mib << 20)//(oh*ow*9*c*2))
    ppb = 256//(c//8)
    outputs = []
    for part in x.split(chunk):
        n = len(part)
        col = x.new_empty((n*oh*ow, 9*c))
        _launch(_CONV, col, part, (oh*ow+ppb-1)//ppb, ppb*(c//8), n, h, w, oh, ow, c//8, stride)
        if pool:
            outputs.append(maxpool_relu_nhwc(F.linear(col, weight, conv.bias).view(n, oh, ow, -1)))
        else:
            outputs.append(torch._addmm_activation(conv.bias, col, weight.t()).view(n, oh, ow, -1))
        del col
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
