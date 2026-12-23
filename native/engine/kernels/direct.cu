namespace direct {
typedef unsigned char u8;
__device__ int reflect(int i, int n) { return min(abs(i), 2*n-2-i); }

__device__ float gray(int r, int g, int b) {
    return (9798*r + 19235*g + 3735*b + 16384) >> 15;
}

__device__ int3 area(const u8 *src, int dx, int dy) {
    int3 s = make_int3(0,0,0);
    #pragma unroll
    for(int i=0; i<9; ++i) {
        const u8 *p = src + (i%3)*dx + (i/3)*dy;
        s.x+=p[0]; s.y+=p[1]; s.z+=p[2];
    }
    return make_int3((s.x+4)/9, (s.y+4)/9, (s.z+4)/9);
}

__device__ void highpass(float *a, float *tmp, int w, int h) {
    const float k[8]={.134598348f,.127324582f,.107777932f,.081638025f,
                      .055335035f,.033562395f,.018215906f,.008846951f};
    __syncthreads();
    for(int t=threadIdx.x; t<w*h; t+=blockDim.x) {
        int x=t%w;
        float val=k[0]*a[t];
        #pragma unroll
        for(int i=1;i<=7;i++)
            val+=k[i]*(a[t-x+reflect(x-i,w)]+a[t-x+reflect(x+i,w)]);
        tmp[t]=val;
    }
    __syncthreads();
    for(int t=threadIdx.x; t<w*h; t+=blockDim.x) {
        int y=t/w, x=t%w;
        float val=k[0]*tmp[t];
        #pragma unroll
        for(int i=1;i<=7;i++)
            val+=k[i]*(tmp[x+w*reflect(y-i,h)]+tmp[x+w*reflect(y+i,h)]);
        a[t]-=val;
    }
    __syncthreads();
}

__device__ float sum32(float v) {
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    return v;
}

__device__ float zncc(const float *a, int w, const float *q, int n, float *stdq) {
    float s=0, ss=0, r=0, rr=0, dot=0;
    for(int t=threadIdx.x%32;t<n*n;t+=32) {
        float x=a[t/n*w+t%n], y=q[t/n*128+t%n];
        s+=x; ss+=x*x; r+=y; rr+=y*y; dot+=x*y;
    }
    s=sum32(s); ss=sum32(ss); r=sum32(r); rr=sum32(rr); dot=sum32(dot);
    float inv=1.f/(n*n);
    float v=fmaxf(0.f,rr-r*r*inv);
    *stdq=sqrtf(v*inv);
    float den=sqrtf(v*fmaxf(0.f,ss-s*s*inv));
    return den>1.e-6f ? (dot-r*s*inv)/den : 0.f;
}

extern "C" __global__ void al_direct_match(
    const u8 *rgb, const int *meta, const float *queries, float *work, int *centers
) {
    int b=blockIdx.x, tid=threadIdx.x, warp=tid/32, lane=tid%32;
    meta+=b*6;
    const u8 *src=rgb+meta[0];
    int dx=meta[1], dy=meta[2], w=meta[3], h=meta[4];
    const int N=128*128;
    const float *q=queries+meta[5]*7*N;
    float *a=work+b*2*152*152, *tmp=a+152*152;
    __shared__ float scores[29*29];
    for(int t=tid;t<w*h;t+=512) {
        int3 v=area(src+3*((t%w)*dx+(t/w)*dy),dx,dy);
        a[t]=gray(v.x,v.y,v.z);
    }
    highpass(a,tmp,w,h);
    int count=(w-123)*(h-123);
    float stdq;
    for(int i=warp;i<count;i+=16) {
        int x=i%(w-123), y=i/(w-123);
        float cc=zncc(a+y*w+x,w,q+258,124,&stdq);
        if(!lane) scores[i]=cc;
    }
    __syncthreads();
    if(!tid) {
        int win=0;
        for(int i=1;i<count;i++) if(scores[i]>scores[win]) win=i;
        centers[2*b]=max(0,min(3*(w-128),3*(win%(w-123)-2)));
        centers[2*b+1]=max(0,min(3*(h-128),3*(win/(w-123)-2)));
    }
}

extern "C" __global__ void al_direct_phase(
    const u8 *rgb,const int *meta,const float *queries,float *work,const int *centers,float *phases
) {
    int b=blockIdx.x, tid=threadIdx.x, warp=tid/32, lane=tid%32;
    meta+=b*6;
    const u8 *src=rgb+meta[0];
    int dx=meta[1], dy=meta[2], w=meta[3], h=meta[4];
    const int N=128*128;
    const float *q=queries+meta[5]*7*N;
    float *a=work+(b*9+blockIdx.y)*2*129*129, *tmp=a+129*129;
    int phase=blockIdx.y, cx=centers[2*b], cy=centers[2*b+1];
    float stdq;
    int x0=cx-2+phase%3, y0=cy-2+phase/3;
    for(int t=tid;t<129*129;t+=512) {
        int x=min(w*3-3,max(0,x0+t%129*3)), y=min(h*3-3,max(0,y0+t/129*3));
        int3 v=area(src+x*dx+y*dy,dx,dy);
        a[t]=gray(v.x,v.y,v.z);
    }
    highpass(a,tmp,129,129);
    if(warp<4) {
        int x=x0+3*(warp%2), y=y0+3*(warp/2);
        float cc=zncc(a+(2+warp/2)*129+2+warp%2,129,q+258,124,&stdq);
        if(!lane) phases[(b*9+phase)*4+warp]=(x>=0 && y>=0 && x<=min(cx+2,3*w-384) &&
            y<=min(cy+2,3*h-384)) ? cc : -2;
    }
}

extern "C" __global__ void al_direct_finish(
    const u8 *rgb,const int *meta,const float *queries,float *work,const int *centers,
    const float *phases,u8 *patch,float *out
) {
    int b=blockIdx.x, tid=threadIdx.x, warp=tid/32, lane=tid%32;
    meta+=b*6; out+=b*5; patch+=b*128*128*3;
    const u8 *src=rgb+meta[0];
    int dx=meta[1], dy=meta[2];
    const int N=128*128;
    const float *q=queries+meta[5]*7*N;
    float *a=work+b*2*152*152, *tmp=a+152*152;
    __shared__ float scores[16], texture[12], rgbcc, l1, threshold;
    __shared__ int bx,by;
    float stdq;
    if(!tid) {
        out[0]=out[1]=out[2]=out[3]=out[4]=0;
        rgbcc=l1=0;
        const float *cc=phases+b*36;
        int win=0;
        for(int i=1;i<36;i++) if(cc[i]>cc[win]) win=i;
        bx=centers[2*b]-2+(win/4)%3+3*(win%2);
        by=centers[2*b+1]-2+win/12+3*((win/2)%2);
    }
    __syncthreads();
    for(int t=tid;t<N;t+=512) {
        int3 v=area(src+(bx+t%128*3)*dx+(by+t/128*3)*dy,dx,dy);
        patch[3*t]=v.x; patch[3*t+1]=v.y; patch[3*t+2]=v.z;
    }
    __syncthreads();
    for(int c=0;c<3;c++) {
        float diff=0;
        for(int t=tid;t<N;t+=512) {
            a[t]=patch[3*t+c];
            if(t%128>=2 && t%128<126 && t/128>=2 && t/128<126)
                diff+=fabsf(a[t]-q[(4+c)*N+t]);
        }
        diff=sum32(diff);
        if(!lane) scores[warp]=diff;
        __syncthreads();
        if(!tid) for(int i=0;i<16;i++) l1+=scores[i];
        highpass(a,tmp,128,128);
        if(!warp) {
            float cc=zncc(a+258,128,q+(1+c)*N+258,124,&stdq);
            if(!tid) rgbcc+=cc/3;
        }
        __syncthreads();
    }
    if(!tid) {out[0]=rgbcc;out[1]=bx+192;out[2]=by+192;out[3]=l1/(3*124*124);}
    if(rgbcc<.985f) return;
    for(int t=tid;t<N;t+=512) a[t]=gray(patch[3*t],patch[3*t+1],patch[3*t+2]);
    highpass(a,tmp,128,128);
    if(warp<12) {
        int block=warp<5?warp:(warp==5?7:(warp==6?8:warp+4));
        int off=258+31*(block%4+128*(block/4));
        float cc=zncc(a+off,128,q+off,31,&stdq);
        if(!lane) {scores[warp]=cc;texture[warp]=stdq;}
    } else if(warp==12) {
        zncc(a+258,128,q+258,124,&stdq);
        if(!lane) threshold=fmaxf(1.5f,.35f*stdq);
    }
    __syncthreads();
    if(!tid) {
        int kept=0;
        for(int i=0;i<12;i++) kept+=texture[i]>=threshold;
        int n=0;
        for(int i=0;i<12;i++) if(kept<4 || texture[i]>=threshold) {
            float val=scores[i]; int j=n++;
            while(j && scores[j-1]>val) {scores[j]=scores[j-1];j--;}
            scores[j]=val;
        }
        float p=.1f*(n-1);int i=(int)p;
        out[4]=scores[i]+(p-i)*(scores[i+1]-scores[i]);
    }
}
} // namespace direct
