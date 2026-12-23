#pragma once
#include <cuda.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/video/tracking.hpp>
#include <sched.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <optional>
#include <vector>

using namespace std;
namespace fs=std::filesystem;
using cv::Mat;
using cv::Rect;
using cv::Point2d;
using cv::Point2f;
using cv::Size;
using H=cv::Matx33d;
using P=CUdeviceptr;
using S=CUstream;
using Peak=array<double,5>;
struct Plane { float *data; intptr_t h,w,angle; };
extern "C" const char *loc_error();
extern "C" int loc_init();
extern "C" int loc_destroy();
extern "C" int loc_search(const Plane *images,int n,const Plane *templates,int nt,int count,Peak *out);
extern "C" int loc_load_enc_b(const char *path);
extern "C" int loc_load_enc_l(const char *path);
extern "C" int loc_load_kp(const char *path);
extern "C" int loc_load_lg(const char *path);
extern "C" int loc_load_dense(const char *path);
extern "C" int loc_match_batch(P x,P w,int b,int n,int c,P y,S s);
extern "C" int loc_gemm_f16(P x,P w,int m,int n,int k,P y,S s,int transposed);
extern "C" int loc_run_enc_b(P x,int b,int h,int w,P g,P d,P mask,S s);
extern "C" int loc_run_enc_l(P x,int b,int h,int w,P g,P d,P mask,S s);
extern "C" int loc_run_kp(P x,int b,int h,int w,P scores,P desc,S s);
extern "C" int loc_run_lg(P k0,P d0,P m0,P k1,P d1,P m1,int b,int m,int n,P out,S s);
extern "C" int loc_run_dense_bb(P x,int b,int h,int w,P fc,P x2,P x1,S s);
extern "C" int loc_run_dense_coarse(P q,P g,int b,int h,int w,int gh,int gw,P qo,P go,S s);
extern "C" int loc_run_dense_fpn(P fc,P x2,P x1,int b,int h,int w,P fine,S s);

inline bool profile=getenv("AERO_PROFILE")!=nullptr;
inline string env(const char *key,string def) { auto v=getenv(key);return v?v:def; }
inline fs::path bin=env("AERO_BIN","/opt/aeroloc/bin");
inline auto tick=chrono::steady_clock::now();
inline map<string,double> times;
inline void mark(string name) {
    auto now=chrono::steady_clock::now();
    times[name]=chrono::duration<double>(now-tick).count();
    tick=now;
    if(profile) cout<<name<<" "<<times[name]<<endl;
}
inline void check(CUresult r){
    if(r==CUDA_SUCCESS) return;
    const char *msg=nullptr;
    cuGetErrorString(r,&msg);
    throw runtime_error(msg?msg:to_string(int(r)));
}
inline void engine(int rc){ if(rc)throw runtime_error(loc_error()); }
inline S stream;
inline CUmodule vision,neural;
struct Grid { unsigned x,y,z; Grid(int x,int y=1,int z=1):x(x),y(y),z(z){} };
template<class... Args> void kernel(const char *name,Grid g,Grid b,Args... args){
    static thread_local map<string,CUfunction> functions;
    CUfunction &f=functions[name];
    if(!f)check(cuModuleGetFunction(&f,strncmp(name,"al_nn_",6)?vision:neural,name));
    void *params[]={&args...};
    check(cuLaunchKernel(f,g.x,g.y,g.z,b.x,b.y,b.z,0,stream,params,nullptr));
}
inline void sync_gpu(){check(cuStreamSynchronize(stream));}
inline int blocks(int n){return (n+255)/256;}
inline void copy_gpu(P dst,P src,size_t n){check(cuMemcpyDtoDAsync(dst,src,n,stream));}
inline void put_gpu(P dst,const void *src,size_t n){check(cuMemcpyHtoDAsync(dst,src,n,stream));}
inline void get_gpu(void *dst,P src,size_t n){check(cuMemcpyDtoHAsync(dst,src,n,stream));}
struct Pinned {
    void *ptr=nullptr;
    size_t cap=0;
    Pinned()=default;
    explicit Pinned(size_t bytes){ensure(bytes);}
    ~Pinned(){if(ptr)cuMemFreeHost(ptr);}
    Pinned(const Pinned&)=delete;
    Pinned& operator=(const Pinned&)=delete;
    void ensure(size_t bytes){
        if(bytes<=cap)return;
        if(ptr){cuMemFreeHost(ptr);ptr=nullptr;cap=0;}
        size_t alloc=max(bytes,size_t(65536));
        check(cuMemHostAlloc(&ptr,alloc,CU_MEMHOSTALLOC_PORTABLE));
        cap=alloc;
    }
    template<class T> T* as(){return static_cast<T*>(ptr);}
};
inline Pinned& staging_d2h(size_t bytes){
    static thread_local Pinned buf;
    buf.ensure(bytes);
    return buf;
}
template<class T> vector<T> read_gpu(P src,size_t n){
    vector<T> out(n);
    if(!n)return out;
    size_t bytes=n*sizeof(T);
    auto &pin=staging_d2h(bytes);
    get_gpu(pin.ptr,src,bytes);
    sync_gpu();
    memcpy(static_cast<void*>(out.data()),pin.ptr,bytes);
    return out;
}
// Allocations and releases are ordered on their owning stream. Views retain their parent.
struct Dev {
    shared_ptr<P> owner;
    P p=0;
    size_t size=0;
    Dev()=default;
    explicit Dev(size_t bytes,bool zero=false):size(bytes){
        if(!bytes)return;
        auto rc=cuMemAllocAsync(&p,bytes,stream);
        if(rc==CUDA_ERROR_OUT_OF_MEMORY){
            sync_gpu();
            CUmemoryPool pool;
            check(cuDeviceGetDefaultMemPool(&pool,0));
            check(cuMemPoolTrimTo(pool,0));
            rc=cuMemAllocAsync(&p,bytes,stream);
        }
        check(rc);
        owner=shared_ptr<P>(new P(p),[s=stream](P *ptr){cuMemFreeAsync(*ptr,s);delete ptr;});
        if(zero)check(cuMemsetD8Async(p,0,bytes,stream));
    }
    Dev view(size_t offset,size_t bytes)const{
        if(offset>size||bytes>size-offset)throw out_of_range("GPU buffer");
        Dev d=*this;d.p+=offset;d.size=bytes;return d;
    }
    Dev part(int i,int n)const{return view(size/n*i,size/n);}
    void put(const void *src)const{put_gpu(p,src,size);}
    template<class T> vector<T> read()const{return read_gpu<T>(p,size/sizeof(T));}
};
template<class T> Dev upload(const vector<T>& a){
    Dev d(a.size()*sizeof(T));d.put(a.data());return d;
}
inline Dev upload(const Mat &im){
    if(!im.isContinuous())return upload(im.clone());
    Dev d(im.total()*im.elemSize());d.put(im.data);return d;
}
inline Mat download(P p,int w,int h){
    Mat im(h,w,CV_8UC3); get_gpu(im.data,p,size_t(w)*h*3);sync_gpu();return im;
}
inline int workers=1;
template<class F> void parallel(int n,F fn,int limit=48){
    if(n<=0)return;
    int count=min({workers,n,limit});
    atomic<int> next{0};
    auto loop=[&]{for(int i;(i=next.fetch_add(1))<n;)fn(i);};
    vector<future<void>> tasks;
    for(int i=1;i<count;i++)tasks.push_back(async(launch::async,loop));
    loop();
    for(auto &t:tasks)t.get();
}
inline vector<int> seq(int n){vector<int> v(n);iota(v.begin(),v.end(),0);return v;}
template<class T> bool has(const vector<T>& v,T x){return find(v.begin(),v.end(),x)!=v.end();}
template<class T> void append(vector<T>& v,T x){if(!has(v,x))v.push_back(x);}
template<class T> vector<T> first(const vector<T>& v,size_t n){return {v.begin(),v.begin()+min(n,v.size())};}
template<class T> vector<T> slice(const vector<T>& v,size_t start,size_t n){
    return {v.begin()+start,v.begin()+min(v.size(),start+n)};
}
template<class T> double median(vector<T> a){
    if(a.empty())return 0;
    sort(a.begin(),a.end());return (a[a.size()/2]+double(a[(a.size()-1)/2]))*.5;
}
inline Mat resize_to(const Mat& a,int w,int h,int mode=cv::INTER_AREA){
    Mat b;cv::resize(a,b,{w,h},0,0,mode);return b;
}
inline Mat color(const Mat &im,int mode){Mat b;cv::cvtColor(im,b,mode);return b;}
inline Mat asfloat(const Mat& a){Mat b;a.convertTo(b,CV_32F);return b;}
inline Mat gray(const Mat &im){return asfloat(color(im,cv::COLOR_RGB2GRAY));}
inline Mat blur_g(const Mat& a,double sigma,int k=0){
    if(sigma<=0)return a;
    Mat b;cv::GaussianBlur(a,b,{k,k},sigma);return b;
}
inline Mat high(const Mat& a){return a-blur_g(a,3,15);}
inline Mat hp2(const Mat& a){Mat g=gray(a);return g-blur_g(g,2);}
inline Mat inner(const Mat &im,int d){return im(Rect(d,d,im.cols-2*d,im.rows-2*d));}
inline double deviation(const Mat &a,const Mat &mask={}){
    cv::Scalar mu,sd;cv::meanStdDev(a,mu,sd,mask);return sd[0];
}
inline Mat rotate90(const Mat &im,int k){
    k=(k%4+4)%4;if(!k)return im;
    Mat b;cv::rotate(im,b,k-1);return b;
}
inline Mat rotate_at(const Mat &im,double angle,int border=cv::BORDER_REFLECT_101){
    if(!angle)return im;
    Mat b;auto m=cv::getRotationMatrix2D(Point2f((im.cols-1)*.5f,(im.rows-1)*.5f),angle,1);
    cv::warpAffine(im,b,m,im.size(),cv::INTER_LINEAR,border);return b;
}
inline Mat rgb(const fs::path& path){
    Mat im=cv::imread(path,cv::IMREAD_COLOR|cv::IMREAD_IGNORE_ORIENTATION);
    if(im.empty())throw runtime_error("cannot decode "+path.string());
    return color(im,cv::COLOR_BGR2RGB);
}
struct Image {
    fs::path path;
    int w,h;
    size_t file_size=0;
    uint64_t file_hash=0;
    Dev small;
    Mat texture;
    int sw()const{return (w+7)/8;}
    int sh()const{return (h+7)/8;}
};
struct Hit {
    Point2d center,origin;
    Mat patch;
    H transform{};
    bool transformed=false,dense=false,embedded=false;
    double valid=0,zn=0,hp0=0,hp=0,loc=0,ctr=0,rgb=0,lab=0,l1=999,block=0;
    double direct=0,dl1=999,rim=0,global=0,diag=0,diff=0;
    int matches=0,tight=0;
    double coverage=0,gauss=0,err=1.5,score=0;
    int inliers()const{return matches?matches:12;}
    double eff()const{return max(direct,hp);}
};
struct Query {
    Mat im;
    bool blurry=false;
    array<Mat,5> tpl,raw_tpl;
    vector<array<Peak,4>> peaks;
    vector<Peak> original;
    vector<int> order,raw,candidates,ranking,seen;
    vector<double> cal;
    map<int,Hit> hits;
    set<int> verified;
    map<int,pair<double,int>> coarse;
    Point2d center;
    string lock;
    double score=0;
    Peak &peak(int j){return peaks[j][0];}
    double best(){return peak(raw.front())[0];}
    bool scan_clear(){
        for(int j:raw)if(!has(ranking,j)&&!verified.count(j))return best()-peak(j)[0]>=.18;
        return true;
    }
    double intra(int j){return peak(j)[0]-peaks[j][1][0];}
    void update(int j,Hit h){if(!hits.count(j))seen.push_back(j);hits[j]=move(h);}
};
inline vector<Query> qs;
inline vector<Image> images;
using Selected=map<int,vector<pair<int,Peak>>>;
struct Job {
    int q,j;
    Peak peak;
    Rect box;
    Dev pixels;
    Mat host()const{return download(pixels.p,box.width,box.height);}
    Point2d offset()const{return Point2d(box.x,box.y);}
};
using Jobs=vector<Job>;
void thumbnails();
void regions(const Selected &,const function<void(const Jobs&)> &);
void release_cache();
void scan(const vector<int>& ids,bool retry,int start,int end);
vector<int> align_queries();
void refine(const vector<int>& pending);
Hit score_patch(const Mat& query,const Mat& warped,double valid);
bool needs_dense(const vector<cv::Vec4f>& pairs);
optional<Hit> solve(const Query&,const Mat&,Point2d,H,const vector<cv::Vec4f>*);
void rank_group(Query& q,bool final,const vector<double>& hub={});
void rank_final(const vector<int>& remaining);
