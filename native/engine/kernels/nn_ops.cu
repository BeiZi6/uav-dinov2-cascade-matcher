// All row reductions use 256 threads. Storage is binary16 unless noted.
using H = unsigned short;
using U = unsigned char;
#define K extern "C" __global__ void
#define D __device__ __forceinline__
#define INDEX(n) int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return
D float f(H x) { float v; asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(x)); return v; }
D H h(float x) { H v; asm("cvt.rn.f16.f32 %0,%1;" : "=h"(v) : "f"(x)); return v; }
D float rnd(float v) { return f(h(v)); }
D float gelu(float v) { return v * .5f * (1.f + erff(v * .7071067812f)); }

template<bool peak=false> D float reduce(float x) {
    __shared__ float lane[8];
    int t = threadIdx.x;
    for (int d=16; d; d/=2) {
        float v = __shfl_xor_sync(0xffffffff, x, d);
        x = peak ? fmaxf(x,v) : x+v;
    }
    __syncthreads();
    if (!(t%32)) lane[t/32] = x;
    __syncthreads();
    x = lane[t%8];
    for (int d=4; d; d/=2) {
        float v = __shfl_xor_sync(0xffffffff, x, d);
        x = peak ? fmaxf(x,v) : x+v;
    }
    return x;
}

K al_nn_dequant_g64_int8_fp16(H *y, const signed char *x, const uint4 *tiles) {
    uint4 tile=tiles[blockIdx.x];
    const H *s=(const H*)(x+tile.w);
    x+=tile.x;
    for(unsigned i=threadIdx.x;i<tile.z;i+=256)
        y[tile.y+i]=tile.w ? h(x[i]*f(s[i/64])) : ((const H*)x)[i];
}

K al_nn_layerscale_add_fp16(H *x, const H *scale, const H *residual, int stride, int n) {
    INDEX(n);
    x[i] = h(f(x[i])*f(scale[i/stride]) + (residual ? f(residual[i]) : 0.f));
}

K al_nn_layernorm_fp16(H *y, const H *x, const H *w, const H *bias, const H *skip, int c, float eps) {
    int off = blockIdx.x*c, t = threadIdx.x;
    if (c <= 1024) {
        float reg[4];
        float sum=0.f;
        int k=0;
        for (int j=t; j<c; j+=256, ++k) {
            float v=f(x[off+j]);
            reg[k]=v;
            sum += v;
        }
        float mean=reduce(sum)/c;
        sum=0.f;
        for (int i=0; i<k; ++i) {
            float a=reg[i]-mean;
            sum += a*a;
        }
        float inv=rsqrtf(reduce(sum)/c+eps);
        for (int i=0, j=t; i<k; ++i, j+=256) {
            H v=h((reg[i]-mean)*inv*f(w[j])+f(bias[j]));
            y[off+j]=skip ? h(f(skip[off+j])+f(v)) : v;
        }
        return;
    }
    float sum=0.f;
    for (int j=t; j<c; j+=256) sum += f(x[off+j]);
    float mean=reduce(sum)/c;
    sum=0.f;
    for (int j=t; j<c; j+=256) {
        float a=f(x[off+j])-mean;
        sum += a*a;
    }
    float inv=rsqrtf(reduce(sum)/c+eps);
    for (int j=t; j<c; j+=256) {
        H v=h((f(x[off+j])-mean)*inv*f(w[j])+f(bias[j]));
        y[off+j]=skip ? h(f(skip[off+j])+f(v)) : v;
    }
}

union Vec8 { uint4 u; H a[8]; };

K al_nn_bias_fp16(H *x, const H *b, int c, int n, float scale) {
    INDEX(n);
    x[i]=h((f(x[i])+(b ? f(b[i%c]) : 0.f))*scale);
}
K al_nn_bias_v8_fp16(uint4 *x, const uint4 *b, int c8, int n8, float scale) {
    INDEX(n8);
    Vec8 vx, vb;
    vx.u=x[i];
    if (b) vb.u=b[i%c8];
    #pragma unroll
    for (int k=0; k<8; ++k) vx.a[k]=h((f(vx.a[k])+(b ? f(vb.a[k]) : 0.f))*scale);
    x[i]=vx.u;
}
K al_nn_bias_relu_fp16(H *x, const H *b, int c, int n) {
    INDEX(n);
    x[i]=h(fmaxf(0.f,f(x[i])+f(b[i%c])));
}
K al_nn_bias_relu_v8_fp16(uint4 *x, const uint4 *b, int c8, int n8) {
    INDEX(n8);
    Vec8 vx, vb;
    vx.u=x[i]; vb.u=b[i%c8];
    #pragma unroll
    for (int k=0; k<8; ++k) vx.a[k]=h(fmaxf(0.f,f(vx.a[k])+f(vb.a[k])));
    x[i]=vx.u;
}
K al_nn_bias_gelu_fp16(H *x, const H *b, int c, int n) {
    INDEX(n);
    x[i]=h(gelu(b ? rnd(f(x[i])+f(b[i%c])) : f(x[i])));
}
K al_nn_bias_gelu_v8_fp16(uint4 *x, const uint4 *b, int c8, int n8) {
    INDEX(n8);
    Vec8 vx, vb;
    vx.u=x[i];
    if (b) vb.u=b[i%c8];
    #pragma unroll
    for (int k=0; k<8; ++k) vx.a[k]=h(gelu(b ? rnd(f(vx.a[k])+f(vb.a[k])) : f(vx.a[k])));
    x[i]=vx.u;
}
K al_nn_bias_lrelu_fp16(H *x, const H *w, const H *b, const H *mean, const H *var, int c, int n) {
    INDEX(n);
    int j=i%c;
    float v=rnd((f(x[i])-f(mean[j]))*rsqrtf(f(var[j])+1.e-5f)*f(w[j])+f(b[j]));
    x[i]=h(v<0 ? .01f*v : v);
}

K al_nn_patch_embed14_fp16(H *y, const U *rgb, int side, int n) {
    INDEX(n);
    int patch=i/588, ch=i/196%3, p=patch%(side*side);
    int row=patch/(side*side)*side*14+p/side*14+i%196/14;
    int col=p%side*14+i%14;
    const float mean[]={.485f,.456f,.406f}, sd[]={.229f,.224f,.225f};
    y[i]=h(rnd(rgb[(row*side*14+col)*3+ch]-rnd(mean[ch]*255))*rnd(1.f/(sd[ch]*255)));
}

K al_nn_add_pos_cls_reg_fp16(H *y, const H *x, const H *prefix, const H *pos, int p, int c, int n) {
    INDEX(n);
    int row=i/c, j=row%(p+5), d=i%c;
    y[i]=j<5 ? prefix[j*c+d] : h(f(x[(row/(p+5)*p+j-5)*c+d])+f(pos[(j-5)*c+d]));
}

K al_nn_add_pos_cls_reg_v8_fp16(uint4 *y, const uint4 *x, const uint4 *prefix, const uint4 *pos, int p, int c8, int n8) {
    INDEX(n8);
    int row=i/c8, j=row%(p+5), d=i%c8;
    if (j<5) { y[i]=prefix[j*c8+d]; return; }
    Vec8 vx, vp, vy;
    vx.u=x[(row/(p+5)*p+j-5)*c8+d];
    vp.u=pos[(j-5)*c8+d];
    #pragma unroll
    for (int k=0; k<8; ++k) vy.a[k]=h(f(vx.a[k])+f(vp.a[k]));
    y[i]=vy.u;
}

K al_nn_qkv_heads_v8_fp16(uint4 *y, const uint4 *x, int rows, int c8, int dim8, int n8) {
    INDEX(n8);
    int d8=i%c8, qkv=(i/c8)%3, row=i/(c8*3);
    int b=row/rows, pos=row%rows, hd=d8/dim8, rem=d8%dim8;
    int heads=c8/dim8;
    size_t dst_plane=(size_t)qkv*(n8/3);
    size_t dst=dst_plane+((size_t)(b*heads+hd)*rows+pos)*dim8+rem;
    y[dst]=x[i];
}

K al_nn_qkv_bias_heads_v8_fp16(uint4 *y, const uint4 *x, const uint4 *bias, int rows, int c8, int dim8, int n8) {
    INDEX(n8);
    int c3=c8*3;
    int col=i%c3, row=i/c3;
    int qkv=col/c8, d8=col-qkv*c8;
    int b=row/rows, pos=row%rows, hd=d8/dim8, rem=d8%dim8;
    int heads=c8/dim8;
    size_t dst_plane=(size_t)qkv*(n8/3);
    size_t dst=dst_plane+((size_t)(b*heads+hd)*rows+pos)*dim8+rem;
    Vec8 vx, vb;
    vx.u=x[i]; vb.u=bias[col];
    #pragma unroll
    for (int k=0; k<8; ++k) vx.a[k]=h(f(vx.a[k])+f(vb.a[k]));
    y[dst]=vx.u;
}

// Pack heads contiguously for strided GEMMs. The coordinate mode rotates adjacent pairs.
K al_nn_heads_fp16(H *y, const H *x, int rows, int c, int dim, int parts, int count,
               const H *coords, const H *freq, int width, int rotate, int reverse) {
    INDEX(count);
    int d=i%c, row=i/c, pos=row%rows;
    int dst=((row/rows*c/dim+d/dim)*rows+pos)*dim+d%dim;
    if (reverse) { y[i]=x[dst]; return; }
    int src=row*c*parts+d;
    if (!rotate) { y[dst]=x[src]; return; }
    float angle;
    if (freq) {
        int a=d%dim/2*2;
        angle=f(coords[row*2])*f(freq[a])+f(coords[row*2+1])*f(freq[a+1]);
    } else {
        angle=(1+(d%4<2 ? pos/width : pos%width))*expf(-.1439115683f*(d/4));
    }
    float v=rnd(f(x[src])*rnd(cosf(angle)));
    float u=rnd(f(x[src^1])*rnd(sinf(angle)));
    y[dst]=h(d%2 ? v+u : v-u);
}

// One warp per 16 queries. The two groups of four accumulators hold rows r and r+8.
D unsigned pair16(H a,H b) { return unsigned(a)|(unsigned(b)<<16); }
D void mma(float *a, unsigned x0,unsigned x1,unsigned x2,unsigned x3,unsigned y0,unsigned y1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3])
        : "r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
}
template<int dim, bool has_mask=true> D void flash(H *out,const H *q,const H *k,const H *v,const U *valid,
                                int rows,int keys,int heads) {
    int t=threadIdx.x, g=(t%32)/4, lane=t%4, tiles=(rows+127)/128;
    int head=blockIdx.x/tiles, base=blockIdx.x%tiles*128+t/32*16;
    int row=base+g;
    q+=head*rows*dim;
    k+=head*keys*dim;
    v+=head*keys*dim;
    if constexpr (has_mask) { if(valid) valid+=head/heads*keys; }
    out+=((head/heads)*rows*heads+head%heads)*dim;
    __shared__ unsigned kv[2][16][dim/2+1];
    unsigned query[dim/4];
    float acc[dim/2]={}, maximum[2]={-1.e30f,-1.e30f}, sum[2]={};
    #pragma unroll
    for(int i=0;i<dim/4;i++) {
        int r=row+(i%2)*8;
        query[i]=r<rows?((const unsigned*)q)[r*(dim/2)+i/2*4+lane]:0;
    }
    const float inv_sqrt_d = (dim==64) ? 0.125f : rsqrtf(float(dim));
    for(int start=0;start<keys;start+=16) {
        __syncthreads();
        constexpr int v4_per_row = dim / 8;
        constexpr int total_v4 = 16 * v4_per_row;
        if (t < total_v4) {
            int p = t / v4_per_row, d4 = t % v4_per_row;
            uint4 u = (start + p < keys) ? ((const uint4*)k)[(start + p) * v4_per_row + d4] : make_uint4(0,0,0,0);
            kv[0][p][d4 * 4 + 0] = u.x; kv[0][p][d4 * 4 + 1] = u.y;
            kv[0][p][d4 * 4 + 2] = u.z; kv[0][p][d4 * 4 + 3] = u.w;
        } else if (t < 2 * total_v4) {
            int idx = t - total_v4;
            int p = idx / v4_per_row, d4 = idx % v4_per_row;
            uint4 u = (start + p < keys) ? ((const uint4*)v)[(start + p) * v4_per_row + d4] : make_uint4(0,0,0,0);
            kv[1][p][d4 * 4 + 0] = u.x; kv[1][p][d4 * 4 + 1] = u.y;
            kv[1][p][d4 * 4 + 2] = u.z; kv[1][p][d4 * 4 + 3] = u.w;
        }
        __syncthreads();
        float scores[8]={};
        #pragma unroll
        for(int j=0;j<2;j++)
            #pragma unroll
            for(int i=0;i<dim/16;i++)
                mma(scores+4*j,query[i*4],query[i*4+1],query[i*4+2],query[i*4+3],
                    kv[0][g+j*8][i*8+lane],kv[0][g+j*8][i*8+lane+4]);
        unsigned prob[4];
        #pragma unroll
        for(int r=0;r<2;r++) {
            float peak=maximum[r];
            #pragma unroll
            for(int i=0;i<4;i++) {
                int col=start+lane*2+i%2+i/2*8;
                float &a=scores[r*2+i%2+i/2*4];
                bool ok = has_mask ? (col<keys && (!valid || valid[col])) : (col<keys);
                a=ok ? a*inv_sqrt_d : -__int_as_float(0x7f800000);
                peak=fmaxf(peak,a);
            }
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
            float alpha=__expf(maximum[r]-peak);
            maximum[r]=peak;
            float den=0;
            #pragma unroll
            for(int i=0;i<2;i++) {
                int ix=r*2+i*4;
                float a=__expf(scores[ix]-peak), b=__expf(scores[ix+1]-peak);
                den+=a+b;
                prob[r+i*2]=pair16(h(a),h(b));
            }
            den+=__shfl_xor_sync(0xffffffff,den,1);
            den+=__shfl_xor_sync(0xffffffff,den,2);
            sum[r]=sum[r]*alpha+den;
            #pragma unroll
            for(int i=0;i<dim/8;i++) {
                acc[i*4+r*2]*=alpha;
                acc[i*4+r*2+1]*=alpha;
            }
        }
        #pragma unroll
        for(int i=0;i<dim/8;i++) {
            unsigned val[2];
            #pragma unroll
            for(int j=0;j<2;j++) {
                int a=lane*2+j*8, d=i*4+g/2, shift=(g%2)*16;
                val[j]=pair16(kv[1][a][d]>>shift,kv[1][a+1][d]>>shift);
            }
            mma(acc+i*4,prob[0],prob[1],prob[2],prob[3],val[0],val[1]);
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++) if(row+r*8<rows) {
        float inv=1.f/fmaxf(sum[r],1.e-20f);
        #pragma unroll
        for(int i=0;i<dim/8;i++) {
            int j=i*4+r*2;
            ((unsigned*)out)[(row+r*8)*heads*(dim/2)+i*4+lane]=pair16(h(acc[j]*inv),h(acc[j+1]*inv));
        }
    }
}
K al_nn_flash_sdpa_fp16(H *out,const H *q,const H *k,const H *v,const U *valid,
                    int rows,int keys,int heads,int dim) {
    if(dim==64) {
        if(!valid) flash<64,false>(out,q,k,v,nullptr,rows,keys,heads);
        else flash<64,true>(out,q,k,v,valid,rows,keys,heads);
    } else {
        flash<32,true>(out,q,k,v,valid,rows,keys,heads);
    }
}

K al_nn_conv1to64_nhwc_fp16(H *y, const H *x, const H *w, const H *bias, int height, int width, int step, int n) {
    // 256 threads per block: 4 warps x 16 pixels (16x4 spatial tile) -> 64 pixels x 64 channels
    int tid = threadIdx.x;
    int ow = width / step, oh = height / step;
    int tiles_x = (ow + 15) / 16, tiles_y = (oh + 3) / 4;
    int tiles_per_img = tiles_x * tiles_y;
    int blk = blockIdx.x;
    int b = blk / tiles_per_img, rem = blk % tiles_per_img;
    int ty0 = (rem / tiles_x) * 4, tx0 = (rem % tiles_x) * 16;

    __shared__ float sw[64][9];
    __shared__ float sb[64];
    __shared__ float sx[10][34]; // max step=2: (4*2+2)=10 rows x (16*2+2)=34 cols

    for (int i = tid; i < 64 * 9; i += 256) sw[i / 9][i % 9] = f(w[i]);
    if (tid < 64) sb[tid] = f(bias[tid]);

    int in_h = 4 * step + 2, in_w = 16 * step + 2;
    int base_y = ty0 * step - 1, base_x = tx0 * step - 1;
    const H *xb = x + (size_t)b * height * width;
    for (int i = tid; i < in_h * in_w; i += 256) {
        int ly = i / in_w, lx = i % in_w;
        int gy = base_y + ly, gx = base_x + lx;
        sx[ly][lx] = ((unsigned)gy < (unsigned)height && (unsigned)gx < (unsigned)width) ? f(xb[gy * width + gx]) : 0.f;
    }
    __syncthreads();

    int c = tid & 63;
    int grp = tid >> 6; // 0..3
    float w0=sw[c][0], w1=sw[c][1], w2=sw[c][2];
    float w3=sw[c][3], w4=sw[c][4], w5=sw[c][5];
    float w6=sw[c][6], w7=sw[c][7], w8=sw[c][8];
    float bc = sb[c];
    for (int p = grp; p < 64; p += 4) {
        int oy = ty0 + (p >> 4), ox = tx0 + (p & 15);
        if (oy >= oh || ox >= ow) continue;
        int ly = (p >> 4) * step, lx = (p & 15) * step;
        float sum = sx[ly][lx]*w0 + sx[ly][lx+1]*w1 + sx[ly][lx+2]*w2
                  + sx[ly+1][lx]*w3 + sx[ly+1][lx+1]*w4 + sx[ly+1][lx+2]*w5
                  + sx[ly+2][lx]*w6 + sx[ly+2][lx+1]*w7 + sx[ly+2][lx+2]*w8;
        y[(((size_t)b * oh + oy) * ow + ox) * 64 + c] = h(fmaxf(0.f, rnd(sum) + bc));
    }
}

K al_nn_im2col3x3_nhwc_v4_fp16(uint4 *y, const uint4 *x, int height, int width, int c8, int step, int start, int n) {
    INDEX(n);
    int p=start+i/c8, ox=p%(width/step), oy=p/(width/step)%(height/step);
    int b=p/((width/step)*(height/step)), c=i%c8;
    #pragma unroll
    for (int j=0; j<9; ++j) {
        int r=oy*step-1+j/3, s=ox*step-1+j%3;
        y[(i/c8*9+j)*c8+c]=((unsigned)r<height && (unsigned)s<width) ?
            x[((b*height+r)*width+s)*c8+c] : make_uint4(0,0,0,0);
    }
}

template<int size> D void pool(H *y, const H *x, const H *w, int width, int c, int i) {
    int row=i/(width/size*c), col=i/c%(width/size);
    int start=(row*width+col)*size*c+i%c;
    float value=w ? 0.f : -65504.f;
    #pragma unroll
    for (int j=0; j<size*size; ++j) {
        float v=f(x[start+(j/size*width+j%size)*c]);
        value=w ? value+v*f(w[j*c+i%c]) : fmaxf(value,v);
    }
    y[i]=h(value);
}
K al_nn_maxpool2x2_nhwc_v4_fp16(uint4 *y, const uint4 *x, int width, int c8, int n8) {
    INDEX(n8);
    int row=i/(width/2*c8), col=i/c8%(width/2);
    int start=(row*width+col)*2*c8+i%c8;
    Vec8 a, b, d, e, z;
    a.u=x[start]; b.u=x[start+c8];
    d.u=x[start+width*c8]; e.u=x[start+(width+1)*c8];
    #pragma unroll
    for (int k=0; k<8; ++k) {
        float v=fmaxf(fmaxf(f(a.a[k]),f(b.a[k])),fmaxf(f(d.a[k]),f(e.a[k])));
        z.a[k]=h(v);
    }
    y[i]=z.u;
}
K al_nn_maxpool4x4_nhwc_fp16(H *y, const H *x, int width, int n) {
    INDEX(n);
    pool<4>(y,x,nullptr,width,256,i);
}
K al_nn_dw_agg4x4_nhwc_fp16(H *y, const H *x, const H *w, int width, int n) {
    INDEX(n);
    pool<4>(y,x,w,width,256,i);
}

K al_nn_add_bilinear4x_lrelu_fp16(H *y, const H *x, int height, int width, int c, int scale, int n) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*8;
    if(i>=n) return;
    int p=i/c, b=p/(height*width);
    float r=fmaxf(0,(p/width%height+.5f)/scale-.5f), s=fmaxf(0,(p%width+.5f)/scale-.5f);
    int h0=height/scale, w0=width/scale;
    int start=((b*h0+int(r))*w0+int(s))*c+i%c;
    int dx=(int(s)+1<w0 ? c : 0), dy=(int(r)+1<h0 ? w0*c : 0);
    r-=int(r); s-=int(s);
    union Vec {uint4 u; H a[8];};
    Vec a,bx,d,e,z;
    a.u=*(const uint4*)(x+start); bx.u=*(const uint4*)(x+start+dx);
    d.u=*(const uint4*)(x+start+dy); e.u=*(const uint4*)(x+start+dy+dx);
    z.u=*(uint4*)(y+i);
    #pragma unroll
    for(int j=0;j<8;j++) {
        float top=f(a.a[j])*(1-s)+f(bx.a[j])*s;
        float bottom=f(d.a[j])*(1-s)+f(e.a[j])*s;
        float v=rnd(f(z.a[j])+rnd(top*(1-r)+bottom*r));
        z.a[j]=h(scale==4 && v<0 ? v*.01f : v);
    }
    *(uint4*)(y+i)=z.u;
}

D float length(const H *x, int c) {
    float s=0;
    for (int j=threadIdx.x; j<c; j+=256) s+=f(x[j])*f(x[j]);
    return fmaxf(1.e-6f,sqrtf(reduce(s)));
}

K al_nn_enc_post_fp16(const H *x, const H *a, const H *b, const H *d, float *clean,
                   float *global, H *blend, H *dense, int p, int c) {
    int row=blockIdx.x, batch=row/(p+1), j=row%(p+1), off=(row+batch*4+(j?4:0))*c;
    a+=off; b+=off; d+=off;
    float na=length(a,c), nb=length(b,c), nd=length(d,c);
    if (!j) {
        float *cls=global+batch*2*c;
        float sum=0;
        for (int k=threadIdx.x; k<c; k+=256) {
            float v=.15f*f(a[k])/na+.25f*f(b[k])/nb+.60f*f(d[k])/nd;
            cls[k]=v; sum+=v*v;
        }
        float scale=rsqrtf(fmaxf(1.e-24f,2*reduce(sum)));
        for (int k=threadIdx.x; k<c; k+=256) cls[k]*=scale;
        return;
    }
    int pix=batch*p+j-1;
    float norm=length(x+off,c);
    if (!threadIdx.x) clean[pix]=norm;
    blend+=pix*c; dense+=pix*c;
    for (int k=threadIdx.x; k<c; k+=256) {
        float v=rnd(.25f*rnd(f(a[k])/rnd(na)));
        v=rnd(v+.35f*rnd(f(b[k])/rnd(nb)));
        blend[k]=h(v+.40f*rnd(f(d[k])/rnd(nd)));
    }
    __syncthreads();
    float n=rnd(length(blend,c));
    for (int k=threadIdx.x; k<c; k+=256) dense[k]=h(f(blend[k])/n);
}

K al_nn_gallery(const H *query,const H *tokens,const float *clean,float2 *out,int k) {
    int i=blockIdx.x, q=blockIdx.y, t=threadIdx.x;
    int side=27-k, count=side*side, lane=t%32;
    __shared__ float best[8];
    __shared__ int loc[8];
    float maxv=-1.e10f;
    int winner=0;
    for (int p=t/32;p<8*count;p+=8) {
        int view=p/count, x=p%side, y=p%count/side;
        float score=0;
        for (int r=0;r<k*k;r++) {
            int a=((q*8+view)*k*k+r)*768, b=i*676+(y+r/k)*26+x+r%k;
            float dot=0;
            for (int c=lane;c<768;c+=32) dot+=f(query[a+c])*f(tokens[b*768+c]);
            score+=clean[b]*dot;
        }
        for (int d=16;d;d/=2) score+=__shfl_down_sync(0xffffffff,score,d);
        if (score>maxv) {maxv=score;winner=p;}
    }
    if (!lane) {best[t/32]=maxv;loc[t/32]=winner;}
    __syncthreads();
    if (!t) {
        int j=0;
        for (int a=1;a<8;a++) if (best[a]>best[j]) j=a;
        out[q*gridDim.x+i]=make_float2(best[j]/(k*k),loc[j]);
    }
}

K al_nn_similarity(const float* const* qg, const H* const* qd, const float* const* qc,
                   const float *pg, const H *pd, const float *pc,
                   float2 *out, int p, int c) {
    int i=blockIdx.x, t=threadIdx.x;
    const float *ga=qg[i], *gb=pg+2*i*c;
    const H *da=qd[i], *db=pd+i*p*c;
    const float *ca=qc[i], *cb=pc+i*p;
    float glob=0, diag=0, weighted=0, sum=0;
    for (int k=t; k<2*c; k+=256) glob+=ga[k]*gb[k];
    for (int k=t; k<p*c; k+=256) {
        float v=f(da[k])*f(db[k]);
        float w=ca[k/c]*cb[k/c];
        weighted+=w*v;
        diag+=v;
        if (!(k%c)) sum+=w;
    }
    glob=reduce(glob);
    sum=reduce(sum);
    diag=reduce(diag);
    weighted=reduce(weighted);
    float sim=sum>1.e-6f ? weighted/sum : diag/p;
    if (!t) out[i]=make_float2(glob,sim>1.01f ? 1.01f : sim);
}

K al_nn_clean_fp16(float *clean, H *weights, int side) {
    __shared__ float sorted[1024];
    int t=threadIdx.x, p=side*side;
    int m=p<=256 ? 256 : (p<=512 ? 512 : 1024);
    clean+=blockIdx.x*p; weights+=blockIdx.x*p;
    for (int i=t; i<m; i+=256) sorted[i]=i<p ? clean[i] : 1.e30f;
    __syncthreads();
    for (int span=2; span<=m; span*=2)
        for (int step=span/2; step; step/=2) {
            for (int i=t; i<m; i+=256) {
                int j=i^step;
                if (j>i && ((sorted[i]>sorted[j]) != bool(i&span))) {
                    float a=sorted[i]; sorted[i]=sorted[j]; sorted[j]=a;
                }
            }
            __syncthreads();
        }
    float med=fmaxf(.001f,sorted[(p-1)/2]), sum=0;
    for (int i=t; i<p; i+=256) sum+=(clean[i]=fminf(1.f,fmaxf(0.f,(2.6f*med-clean[i])/(.8f*med))));
    bool all=reduce(sum)<1.f;
    sum=0;
    for (int i=t; i<p; i+=256) {
        if (all) clean[i]=1;
        float x=(i%side+.5f)/side-.5f, y=(i/side+.5f)/side-.5f;
        sorted[i]=clean[i]*expf(-.5f*(x*x+y*y)/(.65f*.65f));
        sum+=sorted[i];
    }
    float total=reduce(sum);
    for (int i=t; i<p; i+=256) weights[i]=h(sorted[i]/total);
}
K al_nn_global_fp16(float *global, const H *patch, int c) {
    patch+=blockIdx.x*c; global+=(2*blockIdx.x+1)*c;
    float scale=.7071067812f/length(patch,c);
    for (int i=threadIdx.x; i<c; i+=256) global[i]=f(patch[i])*scale;
}

K al_nn_assignment_norm(float *out, const H *sim, const H *z, const U *mask, int m, int n, int transpose) {
    int r=blockIdx.x, b=r/(transpose?n:m), len=transpose?m:n, stride=transpose?n:1;
    sim+=b*m*n+(transpose?r%n:r%m*n);
    mask+=b*len;
    float best=-1.e4f;
    for (int j=threadIdx.x; j<len; j+=256) if(mask[j]) best=fmaxf(best,f(sim[j*stride]));
    best=reduce<true>(best);
    float sum=0;
    for (int j=threadIdx.x; j<len; j+=256) if(mask[j]) sum+=expf(f(sim[j*stride])-best);
    sum=reduce(sum);
    float v=-f(z[r]);
    if (!threadIdx.x) out[r]=best+logf(fmaxf(sum,1.e-30f))+fmaxf(0.f,v)+log1pf(expf(-fabsf(v)));
}
K al_nn_assignment(float *out, const H *sim, const float *a, const float *b, const U *ma, const U *mb,
               int m, int n, int size) {
    INDEX(size);
    int r=i/n, s=r/m*n+i%n;
    out[i]=ma[r] && mb[s] ? 2*f(sim[i])-a[r]-b[s] : -1.e4f;
}

K al_nn_warp_crop_fp16(const U *rgb, U *dst, H *gray, const float *mat,
                   int width,int height,int side,int n) {
    INDEX(n);
    float u=i%side,v=(i/side)%side;
    mat+=6*(i/(side*side));
    float x=fminf(width-1.f,fmaxf(0.f,mat[0]*u+mat[1]*v+mat[2]));
    float y=fminf(height-1.f,fmaxf(0.f,mat[3]*u+mat[4]*v+mat[5]));
    int ix=int(x),iy=int(y),dx=ix+1<width?3:0,dy=iy+1<height?width*3:0;
    x-=ix; y-=iy;
    rgb+=3*(iy*width+ix);
    float val=0;
    #pragma unroll
    for(int c=0;c<3;c++) {
        float a=rgb[c]*(1-x)+rgb[c+dx]*x;
        float b=rgb[c+dy]*(1-x)+rgb[c+dy+dx]*x;
        float z=a*(1-y)+b*y;
        if(dst) dst[3*i+c]=__float2uint_rn(z);
        val+=z*(c==0?.299f:c==1?.587f:.114f);
    }
    if(gray) gray[i]=h(val/255.f);
}

K al_nn_area(const U *src,float *dst,int h,int w,int oh,int ow,int n) {
    INDEX(n);
    int b=i/(oh*ow), y=i/ow%oh, x=i%ow;
    int l=x*w/ow,r=((x+1)*w+ow-1)/ow,t=y*h/oh,d=((y+1)*h+oh-1)/oh;
    int3 sum=make_int3(0,0,0);
    for(int j=t;j<d;++j) for(int k=l;k<r;++k) {
        const U *p=src+3*((b*h+j)*w+k);
        sum.x+=p[0];sum.y+=p[1];sum.z+=p[2];
    }
    float norm=1.f/((r-l)*(d-t));
    dst[3*i]=sum.x*norm; dst[3*i+1]=sum.y*norm; dst[3*i+2]=sum.z*norm;
}
K al_nn_lowpass(const float *src,float *dst,float *mono,int h,int w,int n) {
    INDEX(n);
    int area=(h-2)*(w-2),p=i%area,b=i/area;
    src+=3*(b*h*w+p/(w-2)*w+p%(w-2));
    dst+=4*b*area+p;
    float gray=0;
    #pragma unroll
    for(int c=0;c<3;++c) {
        float z=0;
        #pragma unroll
        for(int j=0;j<3;j++) {
            const float *s=src+j*w*3+c;
            z+=(s[0]+2*s[3]+s[6])*(j==1?.125f:.0625f);
        }
        dst[c*area]=z;
        gray+=z*(c==0?.299f:c==1?.587f:.114f);
    }
    mono[i]=gray;
}
K al_nn_highpass(float *dst,const float *src,int h,int w,int n) {
    INDEX(n);
    int a=h*w,p=i%a,x=p%w,y=p/w;
    float *hp=dst+(i/a*4+3)*a;
    src+=i/a*a;
    float sum=0;
    #pragma unroll
    for(int j=-1;j<=1;j++) for(int k=-1;k<=1;k++)
        sum+=src[min(h-1,max(0,y+j))*w+min(w-1,max(0,x+k))];
    hp[p]=src[p]-sum/9.f;
}

K al_nn_prob(const H *logits,float *scores,int side,int n) {
    int cells=n/64, g=threadIdx.x/64, t=threadIdx.x%64;
    int cell=blockIdx.x*4+g;
    bool valid=cell<cells;
    __shared__ float sv[4][65], se[4][65], ssum[4], speak[4];
    float v=-65504.f;
    if (valid) {
        const H *p=logits+65*cell;
        v=f(p[t]);
        sv[g][t]=v;
        if (!t) sv[g][64]=f(p[64]);
    }
    for (int d=16; d; d/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,d));
    if (t==0) speak[g]=v;
    __syncthreads();
    if (valid && t==32) speak[g]=fmaxf(fmaxf(speak[g],v),fmaxf(-65504.f,sv[g][64]));
    __syncthreads();
    float e=0.f;
    if (valid) {
        float peak=speak[g];
        e=__expf(sv[g][t]-peak);
        se[g][t]=e;
        if (!t) se[g][64]=__expf(sv[g][64]-peak);
    }
    __syncthreads();
    if (valid && !t) {
        float sum=0;
        for (int j=0; j<65; j++) sum+=se[g][j];
        ssum[g]=sum;
    }
    __syncthreads();
    if (valid) {
        int cside=side/8, cpi=cside*cside;
        int img=cell/cpi, rem=cell%cpi, cy=rem/cside, cx=rem%cside;
        scores[(img*side+cy*8+t/8)*side+cx*8+t%8]=e/ssum[g];
    }
}
K al_nn_nms(const float *scores,float *kept,int side,int n) {
    INDEX(n);
    int x=i%side,y=i/side%side;
    float v=scores[i];
    kept[i]=0;
    if(x<4 || y<4 || x>=side-4 || y>=side-4 || v<.0005f) return;
    for(int j=-4;j<=4;j++) for(int k=-4;k<=4;k++)
        if(scores[i+j*side+k]>v) return;
    kept[i]=v;
}
K al_nn_sample(const H *desc,const int *ids,H *xy,H *features,U *valid,int side,int count) {
    int p=blockIdx.x,t=threadIdx.x,d=side/8,idx=ids[p];
    if(!t) valid[p]=idx>=0;
    idx=max(idx,0);
    if(!t) {
        xy[p*2]=h(2.f*(idx%side)/side-1.f);
        xy[p*2+1]=h(2.f*(idx/side)/side-1.f);
    }
    float x=(idx%side-3.5f)*(d-1)/(side-4.5f);
    float y=(idx/side-3.5f)*(d-1)/(side-4.5f);
    int a=int(x), b=int(y);
    x-=a; y-=b;
    float value=0;
    for(int j=0;j<4;j++) {
        int col=a+j%2,row=b+j/2;
        const H *src=desc+((p/count*d+min(d-1,row))*d+min(d-1,col))*256;
        float v=f(src[t]);
        float unit=rsqrtf(fmaxf(reduce(v*v),1.e-20f));
        value+=v*unit*(j%2?x:1-x)*(j/2?y:1-y);
    }
    float norm=rsqrtf(fmaxf(reduce(value*value),1.e-20f));
    features[p*256+t]=h(value*norm);
}
K al_nn_dual_norm(const H *sim,float *z,int n,int tr,float scale) {
    int row=blockIdx.x;
    int off=(row/n)*n*n+(tr?row%n:row%n*n), step=tr?n:1;
    float peak=-1.e30f;
    for(int i=threadIdx.x;i<n;i+=256) peak=fmaxf(peak,f(sim[off+i*step])*scale);
    peak=reduce<true>(peak);
    float sum=0;
    for(int i=threadIdx.x;i<n;i+=256) sum+=__expf(f(sim[off+i*step])*scale-peak);
    float logsum=peak+logf(reduce(sum));
    if(!threadIdx.x) z[row]=logsum;
}
K al_nn_dual_max(const H *sim,const float *a,const float *b,float2 *best,int n,float scale) {
    int row=blockIdx.x;
    float score=-1;
    int col=0;
    for(int j=threadIdx.x;j<n;j+=256) {
        float v=__expf(2*scale*f(sim[row*n+j])-a[row]-b[(row/n)*n+j]);
        if(v>score) {score=v; col=j;}
    }
    float top=reduce<true>(score);
    float idx=reduce<true>(score==top?-float(col):-1.e9f);
    if(!threadIdx.x) best[row]=make_float2(top,-idx);
}
K al_nn_fine(const H *a,const H *b,const int4 *pairs,float4 *points,int width,int batch) {
    int id=blockIdx.x,t=threadIdx.x;
    int4 pair=pairs[id];
    int w=width/8;
    if ((unsigned)pair.x >= batch || (unsigned)pair.y >= w*w || (unsigned)pair.z >= w*w ||
        pair.y%w<2 || pair.y%w>=w-2 || pair.y/w<2 || pair.y/w>=w-2 ||
        pair.z%w<2 || pair.z%w>=w-2 || pair.z/w<2 || pair.z/w>=w-2) {
        if (!t) points[id]=make_float4(nanf(""),nanf(""),nanf(""),nanf(""));
        return;
    }
    // Each coarse cell spans four FPN samples. Upsample only the two selected windows.
    __shared__ H tile[164*64];
    __shared__ float scores[6400],norm[164];
    int stride=width/2;
    for(int i=t;i<164*64;i+=256) {
        int p=i/64, c=i%64;
        bool left=p<64;
        int cell=left?pair.y:pair.z;
        int u=left?p%8:(p-64)%10-1;
        int v=left?p/8:(p-64)/10-1;
        float x=(cell%w)*4+.5f*u-.25f, y=(cell/w)*4+.5f*v-.25f;
        int j=((pair.x*stride+int(y))*stride+int(x))*64+c;
        const H *s=(left?a:b)+j;
        x-=int(x); y-=int(y);
        float top=f(s[0])*(1-x)+f(s[64])*x;
        float bottom=f(s[stride*64])*(1-x)+f(s[stride*64+64])*x;
        tile[i]=h(top*(1-y)+bottom*y);
    }
    __syncthreads();
    a=tile; b=tile+64*64;
    for(int i=t;i<6400;i+=256) {
        int p=i/100,q=i%100;
        const H *x=a+p*64,*y=b+q*64;
        float v=0;
        for(int c=0;c<56;c++) v+=f(x[c])*f(y[c]);
        scores[i]=v/64;
    }
    __syncthreads();
    if(t<164) {
        int off=t<64?t*100:t-64,step=t<64?1:100;
        float peak=-1.e30f,sum=0;
        for(int i=off;i<(t<64?off+100:6400);i+=step) peak=fmaxf(peak,scores[i]);
        for(int i=off;i<(t<64?off+100:6400);i+=step) sum+=__expf(scores[i]-peak);
        norm[t]=peak+logf(sum);
    }
    __syncthreads();
    float best=-1.e30f;
    int index=0;
    for(int j=t;j<4096;j+=256) {
        int p=j/64,q=j%64,k=(q/8+1)*10+q%8+1;
        float v=2*scores[p*100+k]-norm[p]-norm[64+k];
        if(v>best) {best=v;index=j;}
    }
    float peak=reduce<true>(best);
    int idx=-int(reduce<true>(peak==best?-float(index):-1.e9f));
    if ((unsigned)idx>=4096) {
        if (!t) points[id]=make_float4(nanf(""),nanf(""),nanf(""),nanf(""));
        return;
    }
    if(!t) {
        int p=idx/64,q=idx%64;
        const H *x=a+p*64;
        float raw[9],top=-1.e30f,s=0,u=0,v=0;
        for(int i=0;i<9;i++) {
            const H *y=b+((q/8+i/3)*10+q%8+i%3)*64;
            float z=0;
            for(int c=56;c<64;c++) z+=f(x[c])*f(y[c]);
            raw[i]=z*.03535534f;
            top=fmaxf(top,raw[i]);
        }
        for(int i=0;i<9;i++) {
            float z=__expf(raw[i]-top);
            s+=z; u+=z*(i%3-1); v+=z*(i/3-1);
        }
        points[id]=make_float4(pair.y%w*8+p%8-3.5f,pair.y/w*8+p/8-3.5f,
                                pair.z%w*8+q%8-3.5f+u/s,pair.z/w*8+q/8-3.5f+v/s);
    }
}
extern "C" __global__ void al_nn_mutual(const float *conf, int *out, int n) {
    int row=threadIdx.x, b=blockIdx.x;
    const float *m=conf+b*n*n;
    __shared__ int col[256], match[256];
    int x=0,y=0;
    for(int i=1;i<n;i++) {
        if(m[row*n+i]>m[row*n+x]) x=i;
        if(m[i*n+row]>m[y*n+row]) y=i;
    }
    col[row]=y;
    __syncthreads();
    match[row]=col[x]==row && m[row*n+x]>-3.9f ? x : -1;
    __syncthreads();
    if(!row) {
        int *p=out+b*(n+1), k=0;
        for(int i=0;i<n;i++) if(match[i]>=0) p[++k]=i*n+match[i];
        p[0]=k;
    }
}
