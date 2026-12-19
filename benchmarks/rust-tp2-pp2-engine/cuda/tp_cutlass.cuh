#pragma once
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>
namespace tp {
using B = cutlass::bfloat16_t;
using R = cutlass::layout::RowMajor;
using C = cutlass::layout::ColumnMajor;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
struct Args {
    cudaStream_t stream;
    B *x, *w, *out, *remote;
    int m, n, k, log_tile;
};

// Reuse CUTLASS predicates and vector widths for both destinations.
// Only the output iterator changes. No global reload or CTA rendezvous.
template<class Base>
struct Mirror : Base {
    struct Params : Base::Params {
        using Base::Params::Params;
        int64_t delta = 0;
    };
    int64_t delta;
    CUTLASS_DEVICE Mirror(Params const& params, B* ptr, typename Base::TensorCoord extent,
            int thread, typename Base::TensorCoord offset, int const* indices)
        : Base(params,ptr,extent,thread,offset,indices), delta(params.delta) {}
    CUTLASS_DEVICE void store(typename Base::Fragment const& fragment) const {
        Base::store(fragment);
        if (delta) Base::store_with_byte_offset(fragment,delta);
    }
};
template<int M,int N,int K,int WM,int WN,int Stages>
int launch(Args a) {
    using Op = cutlass::epilogue::thread::LinearCombination<B,8,float,float>;
    using Gemm = cutlass::gemm::device::Gemm<B,R,B,C,B,R,float,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<M,N,K>,cutlass::gemm::GemmShape<WM,WN,K>,
        cutlass::gemm::GemmShape<16,8,16>,Op,Swizzle,Stages>;
    using Stock = typename Gemm::GemmKernel;
    using E = typename Stock::Epilogue;
    using Epilogue = cutlass::epilogue::threadblock::Epilogue<
        typename E::Shape,typename E::WarpMmaOperator,E::kPartitionsK,
        Mirror<typename E::OutputTileIterator>,typename E::AccumulatorFragmentIterator,
        typename E::WarpTileIterator,typename E::SharedLoadIterator,Op,
        typename E::Padding,E::Base::kFragmentsPerIteration>;
    using Kernel = cutlass::gemm::kernel::Gemm<typename Stock::Mma,Epilogue,Swizzle,false>;
    cutlass::gemm::GemmCoord size(a.m,a.n,a.k);
    auto tiles = Swizzle::get_tiled_shape(size,{M,N,K},1);
    typename Kernel::Params params(size,tiles,{a.x,a.k},{a.w,a.k},{a.out,a.n},{a.out,a.n},{1.f,0.f},nullptr);
    params.swizzle_log_tile = a.log_tile;
    if (a.remote) params.params_D.delta = int64_t(a.remote) - int64_t(a.out);
    int t = 1 << a.log_tile;
    dim3 grid(tiles.m()*t,(tiles.n()+t-1)/t);
    constexpr int bytes = sizeof(typename Kernel::SharedStorage);
    if constexpr (bytes >= 49152) {
        static thread_local int device = -1;
        int current;
        if (auto e = cudaGetDevice(&current)) return e;
        if (current != device) {
            auto e = cudaFuncSetAttribute(cutlass::Kernel<Kernel>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
            if (e) return e;
            device = current;
        }
    }
    cutlass::Kernel<Kernel><<<grid,Kernel::kThreadCount,bytes,a.stream>>>(params);
    return cudaGetLastError();
}
}
