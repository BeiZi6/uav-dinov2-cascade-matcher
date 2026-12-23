namespace corr {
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
extern "C" __global__ void al_corr_fused_unfold_norm_fp16_2d(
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
    int HW = H_sub * W;
    size_t col_stride = (size_t)bs * L;

    if (stride == 1 && kk == 14) {
        int b = blockIdx.z;
        if (b >= bs) return;
        int tx = threadIdx.x;
        int ty = threadIdx.y;
        int bx = blockIdx.x * 32;
        int by = blockIdx.y * 4;
        int tile_w = W - bx;
        if (tile_w > 45) tile_w = 45;
        int tile_h = H_sub - by;
        if (tile_h > 17) tile_h = 17;
        __shared__ float sm[4][17][48];
        const float* im_b = sub_im4 + (size_t)b * (4 * HW);
        int tid = ty * 32 + tx;
        int n_load = tile_h * tile_w;
        for (int c = 0; c < 4; ++c) {
            const float* ch = im_b + (size_t)c * HW;
            for (int idx = tid; idx < n_load; idx += 128) {
                int ly = idx / tile_w;
                int lx = idx - ly * tile_w;
                sm[c][ly][lx] = ch[(by + ly) * W + (bx + lx)];
            }
        }
        __syncthreads();

        int gx = bx + tx;
        int gy = by + ty;
        if (gx >= gw || gy >= sh_sub) return;
        int l = gy * gw + gx;
        u16* out_col = out + (size_t)b * L + l;

        float sum_r = 0.0f;
        for (int c = 0; c < 3; ++c) {
            for (int dy = 0; dy < 14; ++dy) {
                const float* row = &sm[c][ty + dy][tx];
                #pragma unroll
                for (int dx = 0; dx < 14; ++dx) sum_r += row[dx];
            }
        }
        float mean_r = sum_r / 588.0f;

        float sq_r = 0.0f;
        for (int c = 0; c < 3; ++c) {
            for (int dy = 0; dy < 14; ++dy) {
                const float* row = &sm[c][ty + dy][tx];
                #pragma unroll
                for (int dx = 0; dx < 14; ++dx) {
                    float d = row[dx] - mean_r;
                    sq_r += d * d;
                }
            }
        }
        float norm_r = sqrtf(sq_r);
        if (norm_r < 1e-3f) norm_r = 1e-3f;

        int d_idx = 0;
        for (int c = 0; c < 3; ++c) {
            for (int dy = 0; dy < 14; ++dy) {
                const float* row = &sm[c][ty + dy][tx];
                #pragma unroll
                for (int dx = 0; dx < 14; ++dx) {
                    out_col[(size_t)d_idx * col_stride] = f32_to_f16((row[dx] - mean_r) / norm_r);
                    ++d_idx;
                }
            }
        }

        float sum_h = 0.0f;
        for (int dy = 0; dy < 14; ++dy) {
            const float* row = &sm[3][ty + dy][tx];
            #pragma unroll
            for (int dx = 0; dx < 14; ++dx) sum_h += row[dx];
        }
        float mean_h = sum_h / 196.0f;

        float sq_h = 0.0f;
        for (int dy = 0; dy < 14; ++dy) {
            const float* row = &sm[3][ty + dy][tx];
            #pragma unroll
            for (int dx = 0; dx < 14; ++dx) {
                float d = row[dx] - mean_h;
                sq_h += d * d;
            }
        }
        float norm_h = sqrtf(sq_h);
        if (norm_h < 1e-3f) norm_h = 1e-3f;

        for (int dy = 0; dy < 14; ++dy) {
            const float* row = &sm[3][ty + dy][tx];
            #pragma unroll
            for (int dx = 0; dx < 14; ++dx) {
                out_col[(size_t)d_idx * col_stride] = f32_to_f16((row[dx] - mean_h) / norm_h);
                ++d_idx;
            }
        }
        return;
    }

    int l = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (l >= L || b >= bs) return;

    int gy = l / gw;
    int gx = l - gy * gw;
    int y0 = gy * stride;
    int x0 = gx * stride;
    int kk2 = kk * kk;
    int n_raw = 3 * kk2;
    const float* im_b = sub_im4 + (size_t)b * (4 * HW);
    u16* out_col = out + (size_t)b * L + l;

    float sum_r = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const float* ch = im_b + c * HW + y0 * W + x0;
        for (int dy = 0; dy < kk; ++dy) {
            const float* row = ch + dy * W;
            for (int dx = 0; dx < kk; ++dx) sum_r += row[dx];
        }
    }
    float mean_r = sum_r / (float)n_raw;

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

    const float* ch3 = im_b + 3 * HW + y0 * W + x0;
    float sum_h = 0.0f;
    for (int dy = 0; dy < kk; ++dy) {
        const float* row = ch3 + dy * W;
        for (int dx = 0; dx < kk; ++dx) sum_h += row[dx];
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
extern "C" __global__ void al_corr_fused_amax_pool5x5_topk4_2d(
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
} // namespace corr

// One thread per image/query. Prior rows precede new rows on an exact tie.
extern "C" __global__ void al_corr_merge(const float *packed, float *out, const int *ids,
                                         int nq, int pairs, int tk, float scale, int prior) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=pairs) return;
    float *dst=out+((size_t)ids[idx/nq]*nq+idx%nq)*20;
    float a[8][5];
    int k=prior?4:0;
    for(int i=0;i<k;i++) for(int j=0;j<5;j++) a[i][j]=dst[i*5+j];
    for(int i=0;i<tk;i++) {
        for(int j=0;j<4;j++) a[k+i][j==3?4:j]=packed[(j*pairs+idx)*tk+i];
        a[k+i][3]=scale;
    }
    for(int r=0;r<4;r++,dst+=5) {
        int win=-1;
        for(int i=0;i<k+tk;i++) if(isfinite(a[i][0]) && (win<0 || a[i][0]>a[win][0])) win=i;
        if(win<0) {
            dst[0]=-__int_as_float(0x7f800000);
            for(int j=1;j<5;j++) dst[j]=0;
            continue;
        }
        for(int j=0;j<5;j++) dst[j]=a[win][j];
        for(int i=0;i<k+tk;i++) {
            float x=a[i][1]-dst[1], y=a[i][2]-dst[2], d=.55f*fmaxf(a[i][3],dst[3]);
            if(__fmul_rn(x,x)+__fmul_rn(y,y)<=d*d) a[i][0]=-__int_as_float(0x7f800000);
        }
    }
}

namespace tex {
__constant__ float c_g17_20[17] = {
    0.000066916f, 0.000436345f, 0.002215924f, 0.008764150f, 0.026995483f,
    0.064758798f, 0.120985362f, 0.176032663f, 0.199471140f, 0.176032663f,
    0.120985362f, 0.064758798f, 0.026995483f, 0.008764150f, 0.002215924f,
    0.000436345f, 0.000066916f
};

__device__ __forceinline__ int reflect101(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

__device__ __forceinline__ unsigned bitrev(unsigned x, int bits) {
    return __brev(x) >> (32 - bits);
}
} // namespace tex

extern "C" __global__ void al_tex_hp2_h(
    const unsigned char* __restrict__ rgb,
    float* __restrict__ gray_out,
    float* __restrict__ tmp_out,
    int b, int h, int w
) {
    __shared__ float sg[16][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 16;
    int y = blockIdx.y * 16 + ty;
    int img = blockIdx.z;
    if (img >= b || y >= h) return;
    size_t row_off = ((size_t)img * h + y) * w;
    const unsigned char* row_rgb = rgb + row_off * 3;
    for (int lx = tx; lx < 32; lx += 16) {
        int rx = tex::reflect101(bx + lx - 8, w);
        const unsigned char* p = row_rgb + rx * 3;
        sg[ty][lx] = (float)((p[0] * 4899 + p[1] * 9617 + p[2] * 1868 + 8192) >> 14);
    }
    __syncthreads();
    int x = bx + tx;
    if (x >= w) return;
    gray_out[row_off + x] = sg[ty][tx + 8];
    float acc = 0.0f;
    #pragma unroll
    for (int d = -8; d <= 8; ++d) {
        acc += tex::c_g17_20[d + 8] * sg[ty][tx + 8 + d];
    }
    tmp_out[row_off + x] = acc;
}

extern "C" __global__ void al_tex_hp2_v(
    const float* __restrict__ gray_in,
    const float* __restrict__ tmp_in,
    float* __restrict__ hp_out,
    float2* __restrict__ fft_in,
    int b, int h, int w, int fh, int fw
) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 16, by = blockIdx.y * 16;
    int x = bx + tx, y = by + ty;
    int img = blockIdx.z;
    if (img >= b) return;
    if (bx >= w || by >= h) {
        if (x < fw && y < fh) fft_in[((size_t)img * fh + y) * fw + x] = make_float2(0.0f, 0.0f);
        return;
    }
    __shared__ float st[32][16];
    size_t plane = (size_t)img * h * w;
    if (x < w) {
        for (int ly = ty; ly < 32; ly += 16) {
            int ry = tex::reflect101(by + ly - 8, h);
            st[ly][tx] = tmp_in[plane + (size_t)ry * w + x];
        }
    }
    __syncthreads();
    if (x >= fw || y >= fh) return;
    size_t foff = ((size_t)img * fh + y) * fw + x;
    if (x >= w || y >= h) {
        fft_in[foff] = make_float2(0.0f, 0.0f);
        return;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int d = -8; d <= 8; ++d) {
        acc += tex::c_g17_20[d + 8] * st[ty + 8 + d][tx];
    }
    float hp = gray_in[plane + (size_t)y * w + x] - acc;
    hp_out[plane + (size_t)y * w + x] = hp;
    fft_in[foff] = make_float2(hp, 0.0f);
}

extern "C" __global__ void al_tex_integral_rows(
    const float* __restrict__ hp,
    double* __restrict__ s1,
    double* __restrict__ s2,
    int b, int h, int w
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= b * h) return;
    int img = r / h;
    int y = r - img * h;
    int sw = w + 1, sh = h + 1;
    const float* src = hp + ((size_t)img * h + y) * w;
    double* d1 = s1 + ((size_t)img * sh + (y + 1)) * sw;
    double* d2 = s2 + ((size_t)img * sh + (y + 1)) * sw;
    d1[0] = 0.0;
    d2[0] = 0.0;
    double a1 = 0.0, a2 = 0.0;
    for (int x = 0; x < w; ++x) {
        double v = (double)src[x];
        a1 += v;
        a2 += v * v;
        d1[x + 1] = a1;
        d2[x + 1] = a2;
    }
}

extern "C" __global__ void al_tex_integral_cols(
    double* __restrict__ s1,
    double* __restrict__ s2,
    int b, int h, int w
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int sw = w + 1, sh = h + 1;
    if (c >= b * sw) return;
    int img = c / sw;
    int x = c - img * sw;
    double* d1 = s1 + (size_t)img * sh * sw + x;
    double* d2 = s2 + (size_t)img * sh * sw + x;
    d1[0] = 0.0;
    d2[0] = 0.0;
    double a1 = 0.0, a2 = 0.0;
    for (int y = 1; y <= h; ++y) {
        a1 += d1[(size_t)y * sw];
        a2 += d2[(size_t)y * sw];
        d1[(size_t)y * sw] = a1;
        d2[(size_t)y * sw] = a2;
    }
}

template<int MAXN>
__device__ __forceinline__ void tex_fft_rows_impl(float2* __restrict__ data, int n, int logn, int inv) {
    __shared__ float2 sm[MAXN];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float2* ptr = data + (size_t)row * n;
    for (int i = tid; i < n; i += blockDim.x) {
        sm[tex::bitrev((unsigned)i, logn)] = ptr[i];
    }
    __syncthreads();
    float sign = inv ? 6.28318530717958647692f : -6.28318530717958647692f;
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        float ang_step = sign / (float)len;
        for (int bfly = tid; bfly < (n >> 1); bfly += blockDim.x) {
            int blk = bfly / half;
            int j = bfly - blk * half;
            int i0 = blk * len + j;
            int i1 = i0 + half;
            float2 u = sm[i0];
            float2 v = sm[i1];
            float2 t;
            if (len == 2) {
                t = v;
            } else if (len == 4) {
                t = j ? (inv ? make_float2(-v.y, v.x) : make_float2(v.y, -v.x)) : v;
            } else {
                float s, c;
                __sincosf(ang_step * (float)j, &s, &c);
                t = make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
            }
            sm[i0] = make_float2(u.x + t.x, u.y + t.y);
            sm[i1] = make_float2(u.x - t.x, u.y - t.y);
        }
        __syncthreads();
    }
    float scale = inv ? (1.0f / (float)n) : 1.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float2 v = sm[i];
        ptr[i] = make_float2(v.x * scale, v.y * scale);
    }
}

extern "C" __global__ void al_tex_fft_rows(float2* __restrict__ data, int n, int logn, int inv) {
    tex_fft_rows_impl<2048>(data, n, logn, inv);
}

extern "C" __global__ void al_tex_fft_rows_1024(float2* __restrict__ data, int n, int logn, int inv) {
    tex_fft_rows_impl<1024>(data, n, logn, inv);
}

extern "C" __global__ void al_tex_fft_rows_512(float2* __restrict__ data, int n, int logn, int inv) {
    tex_fft_rows_impl<512>(data, n, logn, inv);
}

extern "C" __global__ void al_tex_transpose(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    int b, int h, int w
) {
    __shared__ float2 tile[32][33];
    int img = blockIdx.z;
    if (img >= b) return;
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    const float2* s = src + (size_t)img * h * w;
    if (x < w && y < h) tile[threadIdx.y][threadIdx.x] = s[(size_t)y * w + x];
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    float2* d = dst + (size_t)img * w * h;
    if (ox < h && oy < w) d[(size_t)oy * h + ox] = tile[threadIdx.x][threadIdx.y];
}

extern "C" __global__ void al_tex_mul_pack(
    const float2* __restrict__ fi,
    const float2* __restrict__ ft0,
    const float2* __restrict__ ft1,
    float2* __restrict__ out,
    int b, int plane
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = b * plane;
    if (idx >= total) return;
    int p = idx % plane;
    float2 a = fi[idx];
    float2 t0 = ft0[p];
    float ax = a.x * t0.x + a.y * t0.y;
    float ay = a.y * t0.x - a.x * t0.y;
    if (ft1) {
        float2 t1 = ft1[p];
        float bx = a.x * t1.x + a.y * t1.y;
        float by = a.y * t1.x - a.x * t1.y;
        out[idx] = make_float2(ax - by, ay + bx);
    } else {
        out[idx] = make_float2(ax, ay);
    }
}

extern "C" __global__ void al_tex_score_max(
    const float2* __restrict__ corr,
    const double* __restrict__ s1,
    const double* __restrict__ s2,
    float* __restrict__ out_best,
    int b, int h, int w, int fh, int fw,
    int tw0, int th0, int const0,
    int tw1, int th1, int const1,
    int has1
) {
    int img = blockIdx.x;
    int slot = blockIdx.y;
    if (img >= b || (slot && !has1)) return;
    int tw = slot ? tw1 : tw0;
    int th = slot ? th1 : th0;
    int is_const = slot ? const1 : const0;
    if (w < tw || h < th) return;
    int oh = h - th + 1;
    int ow = w - tw + 1;
    int n_pos = oh * ow;
    int sw = w + 1, sh = h + 1;
    double inv_n = 1.0 / (double)(tw * th);
    const float2* cp = corr + (size_t)img * fh * fw;
    const double* p1 = s1 + (size_t)img * sh * sw;
    const double* p2 = s2 + (size_t)img * sh * sw;

    float best = -1e30f;
    for (int idx = threadIdx.x; idx < n_pos; idx += blockDim.x) {
        int y = idx / ow;
        int x = idx - y * ow;
        float sc;
        if (is_const) {
            sc = 1.0f;
        } else {
            size_t o00 = (size_t)y * sw + x;
            size_t o01 = o00 + tw;
            size_t o10 = (size_t)(y + th) * sw + x;
            size_t o11 = o10 + tw;
            double m1 = p1[o11] - p1[o01] - p1[o10] + p1[o00];
            double m2 = p2[o11] - p2[o01] - p2[o10] + p2[o00];
            double wv = m2 - (m1 * m1) * inv_n;
            if (wv <= 1e-6 || wv < 1e-12 * m2) {
                sc = 0.0f;
            } else {
                float2 cv = cp[(size_t)y * fw + x];
                float num = slot ? cv.y : cv.x;
                float v = num * rsqrtf((float)wv);
                if (v > 1.125f) v = 1.125f;
                else if (v < -1.125f) v = -1.125f;
                sc = v;
            }
        }
        float weighted = sc * (float)(8 * tw);
        if (weighted > best) best = weighted;
    }

    __shared__ float sm[8];
    int tid = threadIdx.x;
    for (int off = 16; off > 0; off >>= 1) best = fmaxf(best, __shfl_down_sync(0xffffffffu, best, off));
    if ((tid & 31) == 0) sm[tid >> 5] = best;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        for (int k = 1; k < 8; ++k) m = fmaxf(m, sm[k]);
        // Atomic-free max across the 2 slots using atomicCAS on int bits (scores can be negative)
        int* addr = (int*)(out_best + img);
        int old = *addr, assumed;
        do {
            assumed = old;
            if (__int_as_float(assumed) >= m) break;
            old = atomicCAS(addr, assumed, __float_as_int(m));
        } while (assumed != old);
    }
}
