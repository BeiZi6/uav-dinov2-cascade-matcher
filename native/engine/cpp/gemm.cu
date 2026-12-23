#include <cutlass/gemm/device/gemm_batched.h>
using H = cutlass::half_t;
using R = cutlass::layout::RowMajor;
using C = cutlass::layout::ColumnMajor;
using namespace cutlass;
template<class B,int alignment>
int product(H *y,H *x,H *w,int m,int n,int k,float beta,int batch,long long sx,long long sw,long long sy,int ld,float alpha,cudaStream_t stream) {
    using Op = gemm::device::GemmBatched<H,R,H,B,H,R,float,arch::OpClassTensorOp,arch::Sm80,
        gemm::GemmShape<128,128,32>,gemm::GemmShape<64,64,32>,gemm::GemmShape<16,8,16>,
        epilogue::thread::LinearCombination<H,alignment,float,float>,gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
        (alignment==8?3:2),alignment,alignment>;
    typename Op::Arguments args({m,n,k},{x,k},sx,{w,ld},sw,{y,n},sy,{y,n},sy,{alpha,beta},batch);
    Op op;
    return int(op(args,nullptr,stream));
}
extern "C" int multiply(H *y,H *x,H *w,int m,int n,int k,float beta,int batch,long long sx,long long sw,long long sy,bool tr,float alpha,cudaStream_t stream) {
    bool vec=((k|n|sx|sw|sy)&7)==0;
    auto fn=tr ? (vec ? product<C,8> : product<C,1>) : (vec ? product<R,8> : product<R,1>);
    return fn(y,x,w,m,n,k,beta,batch,sx,sw,sy,tr?k:n,alpha,stream);
}
