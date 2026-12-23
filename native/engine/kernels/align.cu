namespace align {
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
    float out = s_red[0];
    __syncthreads();
    return out;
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
extern "C" __global__ void al_align_coarse_prep_rg(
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
extern "C" __global__ void al_align_coarse_match_6scales(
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
extern "C" __global__ void al_align_warp_pad152_batch(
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
extern "C" __global__ void al_align_hp152_batch(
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
extern "C" __global__ void al_align_snap_trans_grid25(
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
    for (int rx = 0; rx < 25; rx += 5) {
        int x0 = 8 + rx;
        float s1[5] = {}, s2[5] = {}, sd[5] = {};
        for (int idx = tid; idx < 112 * 112; idx += blockDim.x) {
            int dy = idx / 112;
            int dx = idx - dy * 112;
            float t = tpl[idx];
            const float* row = img + (y0 + dy) * 152 + (x0 + dx);
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                float v = row[r];
                s1[r] += v;
                s2[r] += v * v;
                sd[r] += v * t;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float tot_s1 = block_reduce_sum(s1[r], s_red);
            float tot_s2 = block_reduce_sum(s2[r], s_red);
            float tot_sd = block_reduce_sum(sd[r], s_red);
            if (tid == 0) {
                float var = tot_s2 - (tot_s1 * tot_s1) * (1.0f / 12544.0f);
                float cc = (var > 1e-8f) ? (tot_sd * rsqrtf(var)) : 0.0f;
                out_scores[k * 625 + ry * 25 + rx + r] = cc;
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void al_align_apply_snap_trans(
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

extern "C" __global__ void al_align_winners(
    const int *data, const int *valid, const int *side, const float *x, const float *y,
    const float *sc, const float *ang, float *out, int n, int mode) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const double scales[]={.78,.88,.96,1.04,1.14,1.26};
    const int rot[]={0,-90,180,90};
    int k=((int)nearbyintf(ang[i]/90.f))&3;
    out[i]=0; out[i+n]=x[i]; out[i+2*n]=y[i]; out[i+3*n]=sc[i]; out[i+4*n]=valid[i]?rot[k]:0;
    if (!valid[i]) return;
    auto val=[&](int j,int s){return data[(j*n+i)*6+s];};
    auto score=[&](int j,int s){return __int_as_float(val(j,s));};
    int s=0, j=0;
    for (int r=1;r<6;r++) if (score(0,r)>score(0,s)) s=r;
    if (mode!=1 && score(0,s)>=(mode==2?.88:.82) && val(8,s)>0) {
        if (score(2,s)>score(0,s)) j=2;
    } else {
        j=5; s=0;
        for (int r=1;r<6;r++) if (score(j,r)>score(j,s)) s=r;
    }
    int size=val(8,s), loc=val(j+1,s);
    if (size<=25 || score(j,s)<=-1.f) return;
    double step=(double)side[i]/size;
    double u=(loc%(size-25)+13)*step-.5*side[i], v=(loc/(size-25)+13)*step-.5*side[i];
    out[i]=score(j,s);
    out[i+n]=x[i]+(k==0?u:k==1?-v:k==2?-u:v);
    out[i+2*n]=y[i]+(k==0?v:k==1?u:k==2?-v:-u);
    out[i+3*n]=fmin(600.,fmax(80.,sc[i]*scales[s]));
    out[i+4*n]=rot[k]+(j?5*val(j+2,s)-10:0);
}

// Preserve input order, including ties between alternative peaks for the same image.
extern "C" __global__ void al_align_compact(const float *win, const float *prior,
        const int *query, const int *source, int n, int *indices, int *roi, int *qi, float *cc, double *mat) {
    __shared__ int selected[96];
    int i=threadIdx.x;
    if(i<n) {
        bool good=win[3*n+i]>0 && (win[i]>=.12 || prior[i]>=.67);
        for(int t=0;t<5;t++)good=good && isfinite(win[t*n+i]);
        selected[i]=good;
    }
    __syncthreads();
    if(i>=n)return;
    int k=0;
    for(int t=0;t<i;t++)k+=selected[t];
    if(i==n-1)indices[0]=k+selected[i];
    if(!selected[i])return;
    indices[1+k]=source[i]; roi[k]=source[i]; qi[k]=query[i]; cc[k]=win[i];
    double a=win[4*n+i]*0.017453292519943295, scale=128./fmax(16.,(double)win[3*n+i]);
    double c=cos(a)*scale,s=sin(a)*scale,x=win[n+i]-.5,y=win[2*n+i]-.5;
    double *h=mat+9*k;
    h[0]=c; h[1]=-s; h[2]=63.5-c*x+s*y;
    h[3]=s; h[4]=c; h[5]=63.5-s*x-c*y;
    h[6]=h[7]=0; h[8]=1;
}

extern "C" __global__ void al_align_snap_masks(const int *blur, const int *qi, const int *moved,
                                                int *skip, int *reuse, int n) {
    int i=threadIdx.x;
    if (i<n) {
        skip[i]=!blur[qi[i]] && moved[i];
        reuse[i]=!blur[qi[i]] || !moved[i];
    }
}

extern "C" __global__ void al_align_active(int *alive, const int *blur, const int *qi, int *retry,
        const float *valid, const float *hp, const float *zn, int *active, int n) {
    int i=threadIdx.x;
    if (i>=n) return;
    if (retry) {
        retry[i]=valid[i]>=.50f && hp[i]<.90f && (retry[i] || blur[qi[i]]);
        alive[i]=alive[i] || retry[i];
        active[i]=alive[i];
    } else active[i]=alive[i] && (hp[i]>=.14f || zn[i]>=.38f);
}

extern "C" __global__ void al_align_retries(const int *retry,const int *blur,const int *qi,
        const int *roi,const float *hp,const double *H,const double *initial,
        int *ids,int *q,int *r,float *sigma,double *seeds,int n) {
    int k=0;
    for(int i=0;i<n;i++) if(retry[i]) {
        bool soft=blur[qi[i]];
        for(int j=0;j<=int(soft && hp[i]<.5f);j++,k++) {
            ids[k+1]=i;
            q[k]=qi[i]; r[k]=roi[i]; sigma[k]=soft?1.5f:1.2f;
            for(int t=0;t<9;t++) seeds[9*k+t]=(j?initial:H)[9*i+t];
        }
    }
    ids[0]=k;
}

extern "C" __global__ void al_align_patch(const unsigned char *src, const int *active,
        const float *valid,const float *metrics,int *ids,unsigned char *dst) {
    int i=blockIdx.x;
    if(!active[i] || valid[i]<.45f || (metrics[10*i+3]<.14f && metrics[10*i]<.38f)) return;
    __shared__ int pos;
    if(!threadIdx.x) { pos=atomicAdd(ids,1); ids[pos+1]=i; }
    __syncthreads();
    for (int t=threadIdx.x;t<128*128*3;t+=blockDim.x)
        dst[pos*128*128*3+t]=src[((i*144+t/384+8)*144+8)*3+t%384];
}

extern "C" __global__ void al_align_ecc_and_warp144_batch(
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
extern "C" __global__ void al_align_ecc_blur2_batch(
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

__device__ __noinline__ void gauss_sep_144(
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

__device__ __noinline__ void rgb_to_lab_cv_u8(u8 R, u8 G, u8 B, float& oL, float& oa, float& ob) {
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

__device__ __noinline__ float zncc_box_144(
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

__device__ __forceinline__ double halfwarp_reduce_sum_d(double v) {
    unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

extern "C" __global__ void __launch_bounds__(256, 3) al_align_score_warped_patch_batch(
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

    // 6) _block_metrics: 4x4 grid of 31x31 blocks (16 blocks in parallel, 16 threads/block) + 64x64 center
    float q_std_thr = (tot_mask_cnt >= 64.0) ? fmaxf(1.5f, 0.35f * qhp_std) : 1.5f;
    __shared__ float s_blk_sc[16];
    __shared__ float s_blk_qstd[16];
    __shared__ int s_blk_ok[16];
    {
        int blk = tid >> 4;
        int lane = tid & 15;
        int y0 = 2 + (blk >> 2) * 31;
        int x0 = 2 + (blk & 3) * 31;
        double lb_cnt = 0.0, l_sq = 0.0, l_sw = 0.0;
        for (int idx = lane; idx < 961; idx += 16) {
            int y = y0 + idx / 31, x = x0 + idx % 31;
            int i144 = (y + 8) * 144 + (x + 8);
            const u8* p = w144_rgb + i144 * 3;
            if (p[0] | p[1] | p[2]) {
                lb_cnt += 1.0;
                l_sq += (double)qhp[y * 128 + x];
                l_sw += (double)buf_best[i144];
            }
        }
        double bc = halfwarp_reduce_sum_d(lb_cnt);
        if (bc >= 64.0) {
            double inv_c = 1.0 / bc;
            double mq = halfwarp_reduce_sum_d(l_sq) * inv_c;
            double mw = halfwarp_reduce_sum_d(l_sw) * inv_c;
            double l_qq = 0.0, l_ww = 0.0, l_qw = 0.0;
            for (int idx = lane; idx < 961; idx += 16) {
                int y = y0 + idx / 31, x = x0 + idx % 31;
                int i144 = (y + 8) * 144 + (x + 8);
                const u8* p = w144_rgb + i144 * 3;
                if (p[0] | p[1] | p[2]) {
                    double dq = (double)qhp[y * 128 + x] - mq;
                    double dw = (double)buf_best[i144] - mw;
                    l_qq += dq * dq;
                    l_ww += dw * dw;
                    l_qw += dq * dw;
                }
            }
            double qq = halfwarp_reduce_sum_d(l_qq);
            double ww = halfwarp_reduce_sum_d(l_ww);
            double qw = halfwarp_reduce_sum_d(l_qw);
            if (lane == 0) {
                double den = sqrt(qq * ww);
                s_blk_ok[blk] = 1;
                s_blk_sc[blk] = (den > 1e-6) ? (float)(qw / den) : 0.0f;
                s_blk_qstd[blk] = (float)sqrt(fmax(0.0, qq * inv_c));
            }
        } else {
            if (lane == 0) s_blk_ok[blk] = 0;
        }
    }
    __syncthreads();
    int n_all = 0, n_tex = 0;
    if (tid == 0) {
        for (int blk = 0; blk < 16; ++blk) {
            if (s_blk_ok[blk]) {
                s_all[n_all++] = s_blk_sc[blk];
                if (s_blk_qstd[blk] >= q_std_thr) s_tex[n_tex++] = s_blk_sc[blk];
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

    // 8) LAB sim (a, b ZNCC) + l1_lab (cache wa, wb in buf_tmp, buf_cand to compute rgb_to_lab once!)
    double l_qa = 0.0, l_wa = 0.0, l_qb = 0.0, l_wb = 0.0, l_l1lab = 0.0;
    for (int idx = tid; idx < 124 * 124; idx += blockDim.x) {
        int y = 2 + idx / 124, x = 2 + idx % 124;
        int i144 = (y + 8) * 144 + (x + 8);
        const u8* p = w144_rgb + i144 * 3;
        if (p[0] | p[1] | p[2]) {
            float wL, wa, wb;
            rgb_to_lab_cv_u8(p[0], p[1], p[2], wL, wa, wb);
            buf_tmp[idx] = wa;
            buf_cand[idx] = wb;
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
                float wa = buf_tmp[idx];
                float wb = buf_cand[idx];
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
} // namespace align
