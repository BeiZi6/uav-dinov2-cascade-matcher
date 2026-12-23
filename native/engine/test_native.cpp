// Exercise the production JPEG allocation path with CUDA calls replaced by a host ledger.
#include "cpp/decode.cpp"
#include <cassert>

namespace {
constexpr size_t mib=1ull<<20, available=22ull<<30;
map<P,size_t> live;
size_t current=0,peak=0;
P next_ptr=1ull<<32,done_flag=0;
int trims=0;
bool fail_once=false;
}

extern "C" CUresult cuMemAllocAsync(P *p,size_t size,S){
    if(exchange(fail_once,false)||size>available-current)return CUDA_ERROR_OUT_OF_MEMORY;
    *p=next_ptr;
    size=(size+255)&~size_t(255);
    next_ptr+=size;
    live.emplace(*p,size);
    current+=size;peak=max(peak,current);
    return CUDA_SUCCESS;
}
extern "C" CUresult cuMemFreeAsync(P p,S){
    current-=live.at(p);live.erase(p);return CUDA_SUCCESS;
}
extern "C" CUresult cuMemHostAlloc(void **pp,size_t bytes,unsigned){
    *pp=malloc(bytes);return *pp?CUDA_SUCCESS:CUDA_ERROR_OUT_OF_MEMORY;
}
extern "C" CUresult cuMemFreeHost(void *p){
    free(p);return CUDA_SUCCESS;
}
extern "C" CUresult cuStreamSynchronize(S){return CUDA_SUCCESS;}
extern "C" CUresult cuDeviceGetDefaultMemPool(CUmemoryPool *pool,CUdevice){*pool=nullptr;return CUDA_SUCCESS;}
extern "C" CUresult cuMemPoolTrimTo(CUmemoryPool,size_t){trims++;return CUDA_SUCCESS;}
extern "C" CUresult cuGetErrorString(CUresult,const char **p){*p="simulated error";return CUDA_SUCCESS;}
extern "C" CUresult cuMemsetD8Async(P,unsigned char,size_t,S){return CUDA_SUCCESS;}
extern "C" CUresult cuMemsetD32Async(P,unsigned int,size_t,S){return CUDA_SUCCESS;}
extern "C" CUresult cuMemcpyHtoDAsync(P,const void*,size_t,S){return CUDA_SUCCESS;}
extern "C" CUresult cuMemcpyDtoHAsync(void *dst,P p,size_t size,S){
    memset(dst,0,size);
    if(p==done_flag)fill_n(static_cast<int*>(dst),size/4,1);
    return CUDA_SUCCESS;
}
extern "C" CUresult cuModuleGetFunction(CUfunction *fn,CUmodule,const char *name){
    *fn=reinterpret_cast<CUfunction>(strcmp(name,"al_img_decode_batch_420")==0?2:1);
    return CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction fn,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                                    unsigned,S,void **args,void **){
    if(reinterpret_cast<uintptr_t>(fn)==2)done_flag=*static_cast<P*>(args[25]);
    return CUDA_SUCCESS;
}

int main(){
    constexpr int n=1048;
    images.resize(n);
    auto file=make_shared<File>();
    vector<shared_ptr<File>> raw(n,file);
    vector<shared_ptr<Chunk>> retained;
    size_t cached=0;
    for(auto &im:images){im.w=4032;im.h=3024;}
    for(int start=0;start<n;start+=24){
        file->data.resize(1+12*mib+(start/24)*65536);
        file->hdr.pos=1;
        auto batch=make_shared<Chunk>();
        auto ids=seq(min(24,n-start));
        for(int &j:ids)j+=start;
        if(!batch->prepare(ids,raw))throw runtime_error("JPEG preparation failed");
        auto flags=batch->thumb();
        assert(all_of(flags.begin(),flags.end(),[](int x){return x!=0;}));
        if(cached+batch->bytes()<=7500*mib){cached+=batch->bytes();retained.push_back(batch);}
    }
    // Allow another full laptop GPU for the fixed-batch pipeline, including its 768 MiB arena.
    constexpr size_t reserve=8192*mib;
    assert(images.back().small.p&&trims==0&&peak+reserve+2048*mib<=available);
    cout<<"1048 thumbnails, simulated 24 GiB with 22 GiB free, cache MiB "<<cached/mib
        <<", peak MiB "<<(peak+mib-1)/mib<<", headroom MiB "<<(available-peak)/mib
        <<", growth trims "<<trims<<endl;
    cout<<"headroom after additional "<<reserve/mib<<" MiB reserve: "<<(available-peak-reserve)/mib<<" MiB"<<endl;
    images.clear();retained.clear();
    assert(live.empty()&&current==0);
    fail_once=true;
    {Dev test(mib);assert(test.p&&trims==1&&current==mib);}
    assert(live.empty()&&!current);
    cout<<"single OOM retry and release passed"<<endl;
}
