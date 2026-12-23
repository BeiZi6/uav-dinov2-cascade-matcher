#include <cuda.h>
#include <opencv2/imgproc.hpp>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <dlfcn.h>

// Only the host ABI is required. No CUDA runtime dependency.
using P = CUdeviceptr;
using S = CUstream;
using I = long long;
using std::string;
using std::to_string;
#ifdef AERO_CUTLASS
extern "C" int multiply(P,P,P,int,int,int,float,int,I,I,I,bool,float,S);
#else
extern "C" {
int cublasCreate_v2(void**);
int cublasDestroy_v2(void*);
int cublasSetStream_v2(void*, S);
int cublasSetMathMode(void*, int);
int cublasGemmEx(void*, int,int,int,int,int,const float*,P,int,int,P,int,int,const float*,P,int,int,int,int);
int cublasGemmStridedBatchedEx(void*,int,int,int,int,int,const float*,P,int,int,I,P,int,int,I,const float*,P,int,int,I,int,int,int);
}
#endif

#define API extern "C" __attribute__((visibility("default")))
namespace {
CUmodule mod;
CUcontext ctx;
void *blas;
thread_local S stream;
thread_local std::map<string,CUfunction> funcs;
thread_local string error;
void check(int code, const char *what) {
    if (code) throw std::runtime_error(string(what)+" returned "+to_string(code));
}
#define OK(expr) check((expr),#expr)
#define END catch(const std::exception &e) { error=e.what(); return -1; } return 0
void require(bool valid) { if (!valid) throw std::invalid_argument("invalid shape, pointer, state or weights"); }
int grid(int n) { return (n+255)/256; }
template<class... A> void launch(const char *key, int blocks, int shared, A... args) {
    CUfunction &fn=funcs[key];
    if (!fn) OK(cuModuleGetFunction(&fn,mod,key));
    void *params[]={&args...};
    OK(cuLaunchKernel(fn,blocks,1,1,256,1,1,shared,stream,params,nullptr));
}
template<class... A> void op(const char *key, int n, A... args) {
    launch(key,grid(n),0,args...,n);
}

// Row-major y = x @ w.T. Batched products also support untransposed values.
void mm(P y,P x,P w,int m,int n,int k,float beta=0,int batch=1,I sx=0,I sw=0,I sy=0,
        bool transpose=true,float alpha=1) {
#ifdef AERO_CUTLASS
    OK(multiply(y,x,w,m,n,k,beta,batch,sx,sw,sy,transpose,alpha,stream));
#else
    constexpr int half=2, fp32=68, tensor=99;
    int ld=transpose?k:n;
    if (batch==1)
        OK(cublasGemmEx(blas,transpose,0,n,m,k,&alpha,w,half,ld,x,half,k,&beta,y,half,n,fp32,tensor));
    else
        OK(cublasGemmStridedBatchedEx(blas,transpose,0,n,m,k,&alpha,w,half,ld,sw,x,half,k,sx,
                                      &beta,y,half,n,sy,batch,fp32,tensor));
#endif
}

struct Buffer {
    P ptr=0;
    void alloc(size_t size) { OK(cuMemAlloc(&ptr,size)); }
    void reset() { if(ptr) cuMemFree(ptr); ptr=0; }
    ~Buffer() { reset(); }
};
struct Model {
    Buffer storage;
    std::map<string,std::pair<P,size_t>> tensors;
    P get(const string &name,size_t n) const {
        auto it=tensors.find(name);
        if (it==tensors.end() || it->second.second!=n) throw std::runtime_error("invalid tensor "+name);
        return it->second.first;
    }
    void load(const char *path,const char *name) {
        require(path && blas);
        struct Mapping {
            char *data=nullptr;
            size_t size=0;
            ~Mapping() { if(data) munmap(data,size); }
        } file;
        int fd=open(path,O_RDONLY);
        if(fd<0) throw std::runtime_error("cannot open "+string(path));
        struct stat st{};
        bool valid=!fstat(fd,&st) && st.st_size>=64 && st.st_size<=400000000;
        if(valid) {
            file.size=st.st_size;
            file.data=(char*)mmap(nullptr,file.size,PROT_READ,MAP_PRIVATE,fd,0);
        }
        close(fd);
        require(valid && file.data!=MAP_FAILED && !memcmp(file.data,"LOC01",6)
                && !strncmp(file.data+8,name,24));
        struct Header { char key[112]; uint64_t n,packed; };
        struct Tile { unsigned src,dst,n,scale; };
        std::vector<Tile> tiles;
        size_t total=0;
        for(size_t pos=64;pos<file.size;) {
            Header e;
            require(pos+sizeof(e)<=file.size);
            memcpy(&e,file.data+pos,sizeof(e));
            pos+=sizeof(e);
            require(!e.key[111] && e.n>0 && e.n<=8000000 && (e.packed==0 || (e.packed==1 && e.n%64==0)));
            require(total+2*e.n<700000000 && tensors.emplace(e.key,std::make_pair(total,e.n)).second);
            for(unsigned i=0;i<e.n;i+=4096)
                tiles.push_back({unsigned(pos+i*(e.packed?1:2)),unsigned(total/2+i),
                                 unsigned(std::min<size_t>(4096,e.n-i)),e.packed?unsigned(pos+e.n+i/32):0});
            size_t len=e.packed?e.n+e.n/32:e.n*2;
            pos=(pos+len+63)&~size_t(63);
            require(pos<=file.size);
            total+=(e.n*2+63)&~size_t(63);
        }
        require(total && total<700000000);
        Buffer scratch;
        size_t offset=(file.size+255)&~size_t(255);
        scratch.alloc(offset+tiles.size()*sizeof(Tile));
        storage.alloc(total);
        for(auto &kv:tensors) kv.second.first+=storage.ptr;
        OK(cuMemcpyHtoDAsync(scratch.ptr,file.data,file.size,stream));
        OK(cuMemcpyHtoDAsync(scratch.ptr+offset,tiles.data(),tiles.size()*sizeof(Tile),stream));
        launch("al_nn_dequant_g64_int8_fp16",tiles.size(),0,storage.ptr,scratch.ptr,scratch.ptr+offset);
        int c=!strcmp(name,"enc_b")?768:!strcmp(name,"enc_l")?1024:0;
        for(int i=0;c && i<(c==768?12:24);++i) {
            string prefix="blocks."+to_string(i)+".";
            for(int j=1;j<=2;j++) {
                string p=prefix+(j==1?"attn.proj":"mlp.fc2");
                P gamma=get(prefix+"ls"+to_string(j)+".gamma",c);
                int k=j==1?c:c*4;
                op("al_nn_layerscale_add_fp16",c*k,get(p+".weight",c*k),gamma,P(0),k);
                op("al_nn_layerscale_add_fp16",c,get(p+".bias",c),gamma,P(0),1);
            }
        }
        OK(cuStreamSynchronize(stream));
    }
} enc_b,enc_l,kp,lg,dense;

// One reusable arena, serialized across streams by an event. Calls on one host thread.
Buffer arena;
CUevent ready;
size_t used;
constexpr size_t capacity=768ull<<20;
P take(size_t count) {
    if (count>(capacity-used)/2) throw std::length_error("workspace exhausted");
    P addr=arena.ptr+used;
    used+=(count*2+255)&~size_t(255);
    return addr;
}
struct Run {
    Run(S s) {
        require(blas && ready);
        OK(cuStreamWaitEvent(s,ready,0));
#ifndef AERO_CUTLASS
        OK(cublasSetStream_v2(blas,s));
#endif
        stream=s;
        used=0;
    }
    ~Run() { cuEventRecord(ready,stream); }
};

// Run serializes access to both scratch and graph I/O. Caller buffers may move.
struct Binding { P address; size_t bytes; };
std::map<std::pair<char,int>, CUgraphExec> graphs;
void clear_graphs() {
    for(auto &it:graphs) if(it.second) cuGraphExecDestroy(it.second);
    graphs.clear();
}
template<class F>
void replay(char model,int b,int inputs,std::initializer_list<Binding> args,F run,bool in_place=false) {
    P p[7];
    int i=0;
    for(auto a:args) { require(a.address); p[i++]=a.address; }
    if(!stream || !b || getenv("AERO_EAGER")) { run(p); return; }
    auto &exec=graphs[{model,b}];
    P end=arena.ptr+capacity;
    i=0;
    for(auto a:args) {
        end=(end-a.bytes)&~P(255);
        p[i]=end;
        if(i++<inputs) OK(cuMemcpyDtoDAsync(end,a.address,a.bytes,stream));
    }
    if(!exec) {
        CUgraph graph=nullptr;
        OK(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        try {
            run(p);
            require(arena.ptr+used<=end);
        } catch(...) {
            cuStreamEndCapture(stream,&graph);
            if(graph) cuGraphDestroy(graph);
            throw;
        }
        OK(cuStreamEndCapture(stream,&graph));
        auto rc=cuGraphInstantiate(&exec,graph,0);
        cuGraphDestroy(graph);
        OK(rc);
    }
    OK(cuGraphLaunch(exec,stream));
    i=0;
    for(auto a:args) {
        if(in_place || i>=inputs) OK(cuMemcpyDtoDAsync(a.address,p[i],a.bytes,stream));
        ++i;
    }
}
void bias(P x,P b,int m,int c,float scale=1) {
    if(!(c&7)) launch("al_nn_bias_v8_fp16",grid(m*(c/8)),0,x,b,c/8,m*(c/8),scale);
    else launch("al_nn_bias_fp16",grid(m*c),0,x,b,c,m*c,scale);
}
void linear(const Model &model,string p,P y,P x,int m,int k,int n,bool with_bias=true) {
    mm(y,x,model.get(p+".weight",n*k),m,n,k);
    if(with_bias) bias(y,model.get(p+".bias",n),m,n);
}
void norm(const Model &model,string p,P y,P x,int m,int c,float eps=1.e-5f,P skip=0) {
    launch("al_nn_layernorm_fp16",m,0,y,x,model.get(p+".weight",c),model.get(p+".bias",c),skip,c,eps);
}
void heads(P y,P x,int b,int rows,int c,int dim,int parts=1,P coords=0,P freq=0,int width=0,bool reverse=false) {
    int count=b*rows*c;
    launch("al_nn_heads_fp16",grid(count),0,y,x,rows,c,dim,parts,count,coords,freq,width,int(width||freq),int(reverse));
}
void attention(P out,P q,P k,P v,P mask,int b,int m,int n,int c,int dim) {
    int heads=c/dim;
    launch("al_nn_flash_sdpa_fp16",b*heads*((m+127)/128),0,out,q,k,v,mask,m,n,heads,dim);
}

void encode(const Model &model,int c,P image,int batch,int height,int width,P global,P dense_out,P clean) {
    require(image && global && dense_out && clean && batch>0 && batch<=1024 && height==width &&
            (width==196 || width==224 || width==252 || width==364));
    int side=height/14,p=side*side,n=p+5,layers=c==768?12:24;
    for(int base=0;base<batch;) {
        used=0;
        int b=std::min(batch-base,16000/n), rows=b*n, count=rows*c;
        P x=take(count), tmp=take(count), proj=take(4*count), packed=take(3*count);
        P last[]={take(count),take(count),take(count)};
        op("al_nn_patch_embed14_fp16",b*p*588,tmp,image+I(base)*height*width*3,side);
        linear(model,"patch_embed.proj",proj,tmp,b*p,588,c);
        op("al_nn_add_pos_cls_reg_v8_fp16",count/8,x,proj,model.get("prefix",5*c),
           model.get("pos"+to_string(width),p*c),p,c/8);
        for(int i=0;i<layers;i++) {
            string key="blocks."+to_string(i)+".";
            norm(model,key+"norm1",tmp,x,rows,c,1.e-6f);
            linear(model,key+"attn.qkv",proj,tmp,rows,c,c*3,false);
            op("al_nn_qkv_bias_heads_v8_fp16",3*count/8,packed,proj,model.get(key+"attn.qkv.bias",c*3),n,c/8,8);
            attention(tmp,packed,packed+2*count,packed+4*count,0,b,n,n,c,64);
            bias(x,model.get(key+"attn.proj.bias",c),rows,c);
            mm(x,tmp,model.get(key+"attn.proj.weight",c*c),rows,c,c,1);
            norm(model,key+"norm2",tmp,x,rows,c,1.e-6f);
            mm(proj,tmp,model.get(key+"mlp.fc1.weight",4*c*c),rows,c*4,c);
            op("al_nn_bias_gelu_v8_fp16",4*count/8,proj,model.get(key+"mlp.fc1.bias",4*c),4*c/8);
            bias(x,model.get(key+"mlp.fc2.bias",c),rows,c);
            mm(x,proj,model.get(key+"mlp.fc2.weight",4*c*c),rows,c,c*4,1);
            if(i>=layers-3) norm(model,"norm",last[i-layers+3],x,rows,c,1.e-6f);
        }
        P g=global+I(base)*c*8, mask=clean+I(base)*p*4;
        launch("al_nn_enc_post_fp16",b*(p+1),0,x,last[0],last[1],last[2],mask,g,tmp,
               dense_out+I(base)*p*c*2,p,c);
        launch("al_nn_clean_fp16",b,0,mask,proj,side);
        mm(packed,proj,tmp,1,c,p,0,b,p,p*c,c,false);
        launch("al_nn_global_fp16",b,0,g,packed,c);
        base+=b;
    }
}

void conv(const Model &model,string key,P y,P x,int b,int h,int w,int in,int out,int step=1,bool relu=true) {
    int m=b*(h/step)*(w/step);
    P weight=model.get(key+".weight",in*out*9), bias_ptr=relu?model.get(key+".bias",out):0;
    if(in==1) {
        int tiles=b*(((w/step)+15)/16)*(((h/step)+3)/4);
        launch("al_nn_conv1to64_nhwc_fp16",tiles,0,y,x,weight,bias_ptr,h,w,step,m*out);
        return;
    }
    size_t mark=used;
    int chunk=std::min(m, (1<<26)/(in*9)/256*256);
    P col=take(chunk*in*9);
    for(int i=0;i<m;i+=chunk) {
        int rows=std::min(chunk,m-i);
        op("al_nn_im2col3x3_nhwc_v4_fp16",rows*(in/8),col,x,h,w,in/8,step,i);
        mm(y+2*i*out,col,weight,rows,out,in*9);
    }
    used=mark;
    if(relu) {
        if(!(out&7)) op("al_nn_bias_relu_v8_fp16",m*(out/8),y,bias_ptr,out/8);
        else op("al_nn_bias_relu_fp16",m*out,y,bias_ptr,out);
    }
}
void keypoints(P gray,int b,int h,int w,P scores,P desc) {
    int pixels=b*h*w;
    P x=take(pixels*64), y=take(pixels*64);
    int c=1;
    for(int i=1;i<=4;++i) {
        string key="conv"+to_string(i);
        int out=i<3?64:128;
        conv(kp,key+"a",y,i==1?gray:x,b,h,w,c,out);
        conv(kp,key+"b",x,y,b,h,w,out,out);
        c=out;
        if(i!=4) {
            op("al_nn_maxpool2x2_nhwc_v4_fp16",b*h*w*(c/8)/4,y,x,w,c/8);
            std::swap(x,y);
            h/=2; w/=2;
        }
    }
    conv(kp,"convPa",y,x,b,h,w,128,256);
    linear(kp,"convPb",scores,y,b*h*w,256,65);
    conv(kp,"convDa",y,x,b,h,w,128,256);
    linear(kp,"convDb",desc,y,b*h*w,256,256);
}
void backbone(P gray,int b,int h,int w,P fc,P x2,P x1) {
    P tmp=take(b*h*w*16);
    conv(dense,"backbone.layer0.rbr_reparam",x1,gray,b,h,w,1,64,2);
    h/=2; w/=2;
    P x=x1;
    for(int stage=1;stage<=3;stage++) {
        int depth=stage==1?2:stage==2?4:14, c=32<<stage;
        P dst=stage==1?x1:stage==2?x2:fc;
        for(int j=0;j<depth;j++) {
            int step=!j && stage>1 ? 2 : 1;
            P y=j%2?dst:tmp;
            string key="backbone.layer"+to_string(stage)+"."+to_string(j)+".rbr_reparam";
            conv(dense,key,y,x,b,h,w,c/step,c,step);
            x=y;
            h/=step; w/=step;
        }
    }
}
void pyramid(P fc,P x2,P x1,int b,int h,int w,P out) {
    int m=b*h*w;
    P a=take(m*8), v=take(m*32), tmp=take(m*32);
    string key="fine_preprocess.layer";
    linear(dense,key+"3_outconv",a,fc,m/64,256,256,false);
    for(int level=2;level>=1;level--) {
        int scale=1<<level,c=64*scale,rows=m/(scale*scale);
        string p=key+to_string(level)+"_outconv";
        linear(dense,p,v,level==2?x2:x1,rows,c/2,c,false);
        launch("al_nn_add_bilinear4x_lrelu_fp16",grid(rows*c/8),0,v,a,h/scale,w/scale,c,2,rows*c);
        conv(dense,p+"2.0",tmp,v,b,h/scale,w/scale,c,c,1,false);
        p+="2.";
        op("al_nn_bias_lrelu_fp16",rows*c,tmp,dense.get(p+"1.weight",c),dense.get(p+"1.bias",c),
           dense.get(p+"1.running_mean",c),dense.get(p+"1.running_var",c),c);
        conv(dense,p+"3",level==2?a:out,tmp,b,h/scale,w/scale,c,c/2,1,false);
    }
}

void coarse_layer(int i,P x,P src,int b,int h,int w,int sh,int sw) {
    used=0;
    int m=h*w/16,n=sh*sw/16,rows=b*h*w;
    string p="loftr_coarse.layers."+to_string(i)+".";
    P q=take(b*m*256),k=take(b*n*256),v=take(b*n*256);
    int cap=b*std::max(m,n)*256;
    P tmp=take(cap),proj=take(cap);
    op("al_nn_dw_agg4x4_nhwc_fp16",b*m*256,tmp,x,dense.get(p+"aggregate.weight",4096),w);
    norm(dense,p+"norm1",tmp,tmp,b*m,256);
    linear(dense,p+"q_proj",proj,tmp,b*m,256,256,false);
    heads(q,proj,b,m,256,32,1,0,0,i%2?0:w/4);
    op("al_nn_maxpool4x4_nhwc_fp16",b*n*256,tmp,src,sw);
    norm(dense,p+"norm1",tmp,tmp,b*n,256);
    linear(dense,p+"k_proj",proj,tmp,b*n,256,256,false);
    heads(k,proj,b,n,256,32,1,0,0,i%2?0:sw/4);
    linear(dense,p+"v_proj",proj,tmp,b*n,256,256,false);
    heads(v,proj,b,n,256,32);
    attention(tmp,q,k,v,0,b,m,n,256,32);
    linear(dense,p+"merge",proj,tmp,b*m,256,256,false);
    P weights=dense.get(p+"mlp.0.weight",512*512);
    P hidden=take(rows*512),msg=take(b*m*512),update=take(rows*256);
    mm(hidden,x,weights,rows,512,256);
    mm(msg,proj,weights+512*256*2,b*m,512,256);
    launch("al_nn_add_bilinear4x_lrelu_fp16",grid(rows*64),0,hidden,msg,h,w,512,4,rows*512);
    linear(dense,p+"mlp.2",update,hidden,rows,512,256,false);
    norm(dense,p+"norm2",x,update,rows,256,1.e-5f,x);
}

void sparse(P k0,P d0,P mask0,P k1,P d1,P mask1,int b,int m,int n,P out) {
    struct Side { P coords,desc,mask,x,q,k,v; int len; };
    Side sides[]={{k0,d0,mask0,0,0,0,0,m},{k1,d1,mask1,0,0,0,0,n}};
    int count=b*std::max(m,n)*256;
    P temp=take(3*count),ctx_out=take(count),msg=take(count);
    for(auto &s:sides) {
        int size=b*s.len*256;
        s.x=take(size); s.q=take(size); s.k=take(size); s.v=take(size);
        OK(cuMemcpyDtoDAsync(s.x,s.desc,size*2,stream));
    }
    for(int i=0;i<9;i++) for(int cross=0;cross<=1;cross++) {
        string p=(cross?"cross_attn.":"self_attn.")+to_string(i)+".";
        for(auto &s:sides) {
            int rows=b*s.len;
            if(cross) {
                linear(lg,p+"to_qk",temp,s.x,rows,256,256);
                heads(s.q,temp,b,s.len,256,64);
                linear(lg,p+"to_v",temp,s.x,rows,256,256);
                heads(s.v,temp,b,s.len,256,64);
            } else {
                linear(lg,p+"Wqkv",temp,s.x,rows,256,768);
                P freq=lg.get("posenc.Wr.weight",64);
                heads(s.q,temp,b,s.len,256,64,3,s.coords,freq);
                heads(s.k,temp+512,b,s.len,256,64,3,s.coords,freq);
                heads(s.v,temp+1024,b,s.len,256,64,3);
            }
        }
        for(int j=0;j<2;j++) {
            auto &s=sides[j], &other=sides[j^cross];
            int rows=b*s.len;
            attention(ctx_out,s.q,cross?other.q:other.k,other.v,other.mask,b,s.len,other.len,256,64);
            linear(lg,p+(cross?"to_out":"out_proj"),msg,ctx_out,rows,256,256);
            P w=lg.get(p+"ffn.0.weight",512*512);
            mm(temp,s.x,w,rows,512,256);
            mm(temp,msg,w+512*256*2,rows,512,256,1);
            bias(temp,lg.get(p+"ffn.0.bias",512),rows,512);
            norm(lg,p+"ffn.1",temp,temp,rows,512);
            op("al_nn_bias_gelu_v8_fp16",rows*64,temp,P(0),64);
            bias(s.x,lg.get(p+"ffn.3.bias",256),rows,256);
            mm(s.x,temp,lg.get(p+"ffn.3.weight",256*512),rows,256,512,1);
        }
    }
    for(auto &s:sides) {
        int rows=b*s.len;
        linear(lg,"log_assignment.8.final_proj",s.q,s.x,rows,256,256);
        bias(s.q,0,rows,256,.25f);
        linear(lg,"log_assignment.8.matchability",s.k,s.x,rows,256,1);
    }
    P sim=take(b*m*n);
    mm(sim,sides[0].q,sides[1].q,m,n,256,0,b,m*256,n*256,m*n);
    launch("al_nn_assignment_norm",b*m,0,ctx_out,sim,sides[0].k,mask1,m,n,0);
    launch("al_nn_assignment_norm",b*n,0,msg,sim,sides[1].k,mask0,m,n,1);
    op("al_nn_assignment",b*m*n,out,sim,ctx_out,msg,mask0,mask1,m,n);
}
void clear() {
    if(ctx) cuCtxSynchronize();
    clear_graphs();
    for(Model *m:{&enc_b,&enc_l,&kp,&lg,&dense}) { m->storage.reset(); m->tensors.clear(); }
    arena.reset();
    if(ready) cuEventDestroy(ready);
#ifndef AERO_CUTLASS
    if(blas) cublasDestroy_v2(blas);
#endif
    if(mod) cuModuleUnload(mod);
    if(ctx) cuDevicePrimaryCtxRelease(0);
    funcs.clear(); ctx=nullptr; ready=nullptr; blas=nullptr; mod=nullptr;
}
void load(Model &model,const char *path,const char *name) {
    Model next;
    OK(cuCtxSetCurrent(ctx));
    OK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    try { next.load(path,name); }
    catch(...) { cuStreamDestroy(stream); stream=nullptr; throw; }
    OK(cuStreamDestroy(stream));
    stream=nullptr;
    if(model.storage.ptr) { OK(cuCtxSynchronize()); clear_graphs(); }
    std::swap(model.storage.ptr,next.storage.ptr);
    model.tensors.swap(next.tensors);
}
void images(P x,int b,int h,int w,int step) {
    require(x && b>0 && b<=1024 && h>0 && w>0 && h<=1024 && w<=1024 && !(h%step) && !(w%step));
}
} // namespace

API const char *loc_error() { return error.c_str(); }
API int loc_init() {
    if(blas && ready) return 0;
    try {
        OK(cuInit(0));
        OK(cuDevicePrimaryCtxRetain(&ctx,0));
        OK(cuCtxSetCurrent(ctx));
        Dl_info info{};
        require(dladdr((void*)loc_init,&info));
        string path=info.dli_fname;
        path=path.substr(0,path.rfind('/')+1)+"aero_nn.cubin";
        OK(cuModuleLoad(&mod,path.c_str()));
#ifdef AERO_CUTLASS
        blas=&arena;
#else
        OK(cublasCreate_v2(&blas));
        OK(cublasSetMathMode(blas,16));
#endif
        arena.alloc(capacity);
        OK(cuEventCreate(&ready,CU_EVENT_DISABLE_TIMING));
    } catch(const std::exception &e) { error=e.what(); clear(); return -1; }
    return 0;
}
API int loc_destroy() { clear(); return 0; }
// Each row contains a float image pointer, height, width and template angle.
struct Plane { float *data; intptr_t h,w,angle; };
using Peak = std::array<double,5>;
API int loc_search(const Plane *images,int n,const Plane *templates,int nt,int count,Peak *out) {
    try {
        require(n>0 && nt>0 && count>0 && images && templates && out);
        cv::parallel_for_(cv::Range(0,n),[&](const cv::Range &r){
            cv::Mat sim;
            for(int i=r.start;i<r.end;++i) {
                const auto &a=images[i];
                cv::Mat im(a.h,a.w,CV_32F,a.data);
                Peak *first=out+size_t(i)*nt*count, *end=first;
                for(int j=0;j<nt;++j) {
                    const auto &t=templates[j];
                    if(t.h>a.h || t.w>a.w) continue;
                    cv::matchTemplate(im,cv::Mat(t.h,t.w,CV_32F,t.data),sim,cv::TM_CCOEFF_NORMED);
                    for(int k=0;k<count;++k) {
                        double score;
                        cv::Point p;
                        cv::minMaxLoc(sim,nullptr,&score,nullptr,&p);
                        *end++={score*(8*t.w),8*p.x+4.*t.w,8*p.y+4.*t.h,8.*t.w,double(t.angle)};
                        if(k+1<count) {
                            cv::Rect box(p.x-t.w/2,p.y-t.h/2,2*(t.w/2),2*(t.h/2));
                            sim(box & cv::Rect(0,0,sim.cols,sim.rows)).setTo(-2);
                        }
                    }
                }
                std::sort(first,end,std::greater<Peak>());
            }
        });
    } END;
}
API int loc_load_enc_b(const char *path) { try { load(enc_b,path,"enc_b"); } END; }
API int loc_load_enc_l(const char *path) { try { load(enc_l,path,"enc_l"); } END; }
API int loc_load_kp(const char *path) { try { load(kp,path,"kp_net"); } END; }
API int loc_load_lg(const char *path) { try { load(lg,path,"match_sparse"); } END; }
API int loc_load_dense(const char *path) { try { load(dense,path,"match_dense"); } END; }

API int loc_match_batch(P x,P w,int b,int n,int c,P y,S s) {
    try {
        Run run(s);
        require(x && w && y && b>0 && n>0 && c>0);
        mm(y,x,w,n,n,c,0,b,I(n)*c,I(n)*c,I(n)*n);
    } END;
}

API int loc_gemm_f16(P x,P w,int m,int n,int k,P y,S s,int transposed) {
    try { Run run(s); require(x && w && y && m>0 && n>0 && k>0); mm(y,x,w,m,n,k,0,1,0,0,0,transposed!=0); } END;
}
API int loc_run_enc_b(P x,int b,int h,int w,P g,P d,P mask,S s) {
    try {
        Run run(s);
        size_t n=b;
        replay('b',h==196 && w==196 && (b==16 || b==32 || b==64)?b:0,1,
               {{x,n*196*196*3},{g,n*768*8},{d,n*196*768*2},{mask,n*196*4}},
               [&](P *p){encode(enc_b,768,p[0],b,h,w,p[1],p[2],p[3]);});
    } END;
}
API int loc_run_enc_l(P x,int b,int h,int w,P g,P d,P mask,S s) {
    try {
        Run run(s);
        size_t n=b;
        replay('l',h==196 && w==196 && (b==16 || b==32 || b==64)?b:0,1,
               {{x,n*196*196*3},{g,n*1024*8},{d,n*196*1024*2},{mask,n*196*4}},
               [&](P *p){encode(enc_l,1024,p[0],b,h,w,p[1],p[2],p[3]);});
    } END;
}
API int loc_run_kp(P x,int b,int h,int w,P scores,P desc,S s) {
    try {
        Run run(s);
        images(x,b,h,w,8); require(scores && desc);
        int step=h==192 && w==192 ? 32 : std::max(1,2000000/(h*w));
        for(int i=0;i<b;i+=step) {
            used=0;
            I pix=I(i)*h*w;
            int count=std::min(step,b-i);
            size_t pixels=size_t(count)*h*w;
            replay('k',h==192 && w==192 && (count==16 || count==32)?count:0,1,
                   {{x+pix*2,pixels*2},{scores+pix/64*130,pixels/64*130},{desc+pix/64*512,pixels*8}},
                   [&](P *p){keypoints(p[0],count,h,w,p[1],p[2]);});
        }
    } END;
}
API int loc_run_lg(P k0,P d0,P m0,P k1,P d1,P m1,int b,int m,int n,P out,S s) {
    try {
        Run run(s);
        require(k0 && d0 && m0 && k1 && d1 && m1 && out && b>0 && b<=1024 && m>0 && n>0 && m<=4096 && n<=4096);
        int step=std::max(1,32768/std::max(m,n));
        for(int i=0;i<b;i+=step) {
            used=0;
            I a=I(i)*m,z=I(i)*n;
            int count=std::min(b-i,step);
            size_t rows=size_t(count)*m;
            replay('s',m==256 && n==256 && (count==16 || count==32 || count==128)?count:0,6,
                   {{k0+a*4,rows*4},{d0+a*512,rows*512},{m0+a,rows},
                    {k1+z*4,rows*4},{d1+z*512,rows*512},{m1+z,rows},{out+a*n*4,rows*n*4}},
                   [&](P *p){sparse(p[0],p[1],p[2],p[3],p[4],p[5],count,m,n,p[6]);});
        }
    } END;
}
API int loc_run_dense_bb(P x,int b,int h,int w,P fc,P x2,P x1,S s) {
    try {
        Run run(s);
        images(x,b,h,w,8); require(fc && x2 && x1);
        int step=std::max(1,5000000/(h*w));
        for(int i=0;i<b;i+=step) {
            used=0;
            I pix=I(i)*h*w;
            int count=std::min(b-i,step);
            size_t pixels=size_t(count)*h*w;
            replay('d',h==192 && w==192 && ((count>=1 && count<=8) || count==64)?count:0,1,
                   {{x+pix*2,pixels*2},{fc+pix*8,pixels*8},{x2+pix*16,pixels*16},{x1+pix*32,pixels*32}},
                   [&](P *p){backbone(p[0],count,h,w,p[1],p[2],p[3]);});
        }
    } END;
}
API int loc_run_dense_coarse(P q,P g,int b,int h,int w,int gh,int gw,P qo,P go,S s) {
    try {
        Run run(s);
        images(q,b,h,w,4); images(g,b,gh,gw,4);
        int area=std::max(h*w,gh*gw);
        require(qo && go && area<=65536);
        if(q!=qo) OK(cuMemcpyDtoDAsync(qo,q,I(b)*h*w*512,s));
        if(g!=go) OK(cuMemcpyDtoDAsync(go,g,I(b)*gh*gw*512,s));
        int step=std::max(1,75000/area);
        for(int j=0;j<b;j+=step) {
            P a=qo+I(j)*h*w*512,z=go+I(j)*gh*gw*512;
            int count=std::min(step,b-j);
            bool fixed=h==24 && w==24 && gh==24 && gw==24 && ((count>=1 && count<=8) || count==64);
            replay('c',fixed?count:0,2,{{a,size_t(count)*h*w*512},{z,size_t(count)*gh*gw*512}},
                [&](P *p){
                    for(int i=0;i<8;i++) {
                        coarse_layer(i,p[0],p[i%2],count,h,w,i%2?gh:h,i%2?gw:w);
                        coarse_layer(i,p[1],p[1-i%2],count,gh,gw,i%2?h:gh,i%2?w:gw);
                    }
                },true);
        }
    } END;
}
API int loc_run_dense_fpn(P fc,P x2,P x1,int b,int h,int w,P fine,S s) {
    try {
        Run run(s);
        images(fc,b,h,w,8); require(x2 && x1 && fine);
        int step=std::max(1,4100000/(h*w));
        for(int i=0;i<b;i+=step) {
            used=0;
            I pix=I(i)*h*w;
            int count=std::min(step,b-i);
            size_t pixels=size_t(count)*h*w;
            replay('p',h==192 && w==192 && ((count>=1 && count<=8) || count==64)?count:0,3,
                   {{fc+pix*8,pixels*8},{x2+pix*16,pixels*16},{x1+pix*32,pixels*32},{fine+pix*32,pixels*32}},
                   [&](P *p){pyramid(p[0],p[1],p[2],count,h,w,p[3]);});
        }
    } END;
}
