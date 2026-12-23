namespace jpg {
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

extern "C" __global__ void al_img_unstuff_count_chunks(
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

extern "C" __global__ void al_img_unstuff_prefix_imgs(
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

extern "C" __global__ void al_img_unstuff_scatter_chunks(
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

extern "C" __global__ void al_img_init_batch_420(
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

extern "C" __global__ void __launch_bounds__(TPB) al_img_sync_batch_420(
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

extern "C" __global__ void al_img_link_batch_420(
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

extern "C" __global__ void al_img_scan_cnt_batch_420(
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

extern "C" __global__ void __launch_bounds__(TPB) al_img_decode_batch_420(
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

extern "C" __global__ void al_img_scan_dc_batch_3comp(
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

extern "C" __global__ void al_img_mark_roi_mcus(
    const i32* __restrict__ roi_img,
    const i32* __restrict__ roi_mx0,
    const i32* __restrict__ roi_my0,
    const i32* __restrict__ roi_bmx,
    const i32* __restrict__ roi_bmy,
    const i64* __restrict__ img_dcd_c0,
    const i32* __restrict__ img_mcux,
    i32* __restrict__ mcu_mask,
    i32* __restrict__ slot_counter,
    i32* __restrict__ slot_img,
    i32* __restrict__ slot_mcu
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
    i32 mcu = my * img_mcux[img] + mx;
    i32* cell = mcu_mask + img_dcd_c0[img] + (i64)mcu;
    if (atomicCAS(cell, -1, -2) == -1) {
        i32 s = atomicAdd(slot_counter, 1);
        *cell = s;
        slot_img[s] = img;
        slot_mcu[s] = mcu;
    }
}

extern "C" __global__ void al_img_invert_mcu_slots(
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

extern "C" __global__ void __launch_bounds__(256) al_img_decode_batch_420_slots(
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
    int j = blk_sub[blockIdx.x] + threadIdx.x;
    int nsub = img_nsub[img];
    int g = img_sub0[img] + j;
    i64 nblocks = img_nblocks[img];
    i64 blk = (j < nsub) ? base[g] : nblocks;
    i64 c0 = img_dcd_c0[img];
    const i32* mslot = mcu_slot + c0;
    // Cached DC needs no prefix scan. The next segment may share its first block.
    bool act = (j < nsub) && (blk < nblocks) && (err[img] == 0);
    if (act && !dcd_y && j + 1 < nsub && base[g + 1] < nblocks) {
        int first = int(blk / 6), last = int(base[g + 1] / 6);
        while (first <= last && mslot[first] < 0) ++first;
        if (first > last) act = false;
    }
    if (!__syncthreads_or(act)) return;
    load_tabs(all_tabs + img * 6, s_tabs);
    __syncthreads();
    if (!act) return;

    u32 nbits = img_nbits[img];
    St s = ent[g];
    u32 end = (u32)(j + 1) * SEG_BITS;
    if (end > nbits) end = nbits;

    i32* dy = dcd_y ? (dcd_y + c0 * 4) : 0;
    i32* dcb = dcd_cb ? (dcd_cb + c0) : 0;
    i32* dcr = dcd_cr ? (dcd_cr + c0) : 0;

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

extern "C" __global__ void __launch_bounds__(128) al_img_idct_slots_420(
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
    if (img < 0) return;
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

extern "C" __global__ void al_img_ycbcr_to_rgb_multi_roi(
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

extern "C" __global__ void al_img_dc_to_rgb8_batch_420(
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


} // namespace jpg
extern "C" __global__ void al_img_segments(unsigned *bytes, int *counts, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        counts[i]=(bytes[i]+511)/512;
        bytes[i]*=8;
    }
}
