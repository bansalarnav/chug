// One complete stage-ending projection. Each CTA covers 64 rows x 64 columns.
// The epilogue can target a peer slot directly, with no grid-wide wait for
// other tiles and no per-row-group GEMM launches.
#include <cuda/atomic>
namespace boundary {
using bf = __nv_bfloat16;
struct Args {
    const bf *x, *w, *residual;
    bf *partial, *out;
    const bf *peer_partial, *peer_residual;
    bf *peer_out;
    unsigned *arrivals;
    int m, n, k;
};
__device__ __forceinline__ void load4(uint32_t *r, const bf *s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        :"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3])
        :"r"((unsigned)__cvta_generic_to_shared(s)));
}
__device__ __forceinline__ void stage(bf *s, Args a, int k) {
    // 128 threads, 4 vectors of eight BF16 values per thread. Extra 8
    // elements in shared row stride to distribute ldmatrix bank accesses.
    #pragma unroll
    for (int i=0;i<4;i++) {
        int row=threadIdx.x/4+32*i, col=8*(threadIdx.x%4);
        int g=(row<64 ? blockIdx.y : blockIdx.x)*64+row%64;
        bool valid=row>=64 || g<a.m;
        const bf *src=(row<64?a.x:a.w)+(valid?g:0)*a.k+k+col;
        unsigned dst=__cvta_generic_to_shared(s+row*40+col);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(valid?16:0):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ uint32_t sum2(const bf *r, const bf *d, const bf *p) {
    return pack_bf16_pair(float(r[0])+float(d[0])+float(p[0]),float(r[1])+float(d[1])+float(p[1]));
}
// mode 0 stores local BF16 projection, 1 emits TP1 residual, 2 reduces TP2.
template<int mode> __global__ void project(Args a) {
    __shared__ __align__(16) bf buf[2][128*40];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int row=(warp/2)*32, col=(warp%2)*32;
    float acc[2][4][4]={};
    stage(buf[0],a,0);
    for(int k=0;k<a.k;k+=32) {
        int page=(k/32)&1;
        if(k+32<a.k) {
            stage(buf[page^1],a,k+32);
            asm volatile("cp.async.wait_group 1;":::"memory");
        } else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll
        for(int z=0;z<32;z+=16) {
            uint32_t x[2][4],w[2][4];
            #pragma unroll
            for(int i=0;i<2;i++) {
                int idx=(16*i+lane%16)*40+z+(lane/16)*8;
                load4(x[i],buf[page]+row*40+idx);
                load4(w[i],buf[page]+(64+col)*40+idx);
            }
            #pragma unroll
            for(int i=0;i<2;i++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    float *v=acc[i][j];
                    mma_m16n8k16_bf16(v[0],v[1],v[2],v[3],x[i][0],x[i][1],x[i][2],x[i][3],
                        w[j/2][j%2],w[j/2][2+j%2],v[0],v[1],v[2],v[3]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<2;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            #pragma unroll
            for(int t=0;t<2;t++) {
                int r=blockIdx.y*64+row+16*i+lane/4+8*t;
                int idx=r*a.n+blockIdx.x*64+col+8*j+2*(lane%4);
                if(r<a.m) {
                    float *v=&acc[i][j][2*t];
                    if constexpr(mode==1) {
                        // Match the original intermediate BF16 rounding.
                        reinterpret_cast<uint32_t*>(a.out)[idx/2]=pack_bf16_pair(
                            float(a.residual[idx])+float(__float2bfloat16(v[0])),
                            float(a.residual[idx+1])+float(__float2bfloat16(v[1])));
                    } else reinterpret_cast<uint32_t*>(a.partial)[idx/2]=pack_bf16_pair(v[0],v[1]);
                }
            }
        }
    }
    if constexpr(mode==2 || mode==4) {
        // The second arrival owns both outputs. No spinning CTA and no
        // cross-device scheduling dependency. A post-GEMM rendezvous protects
        // slot consumption and counter reuse. Requires NVLink native atomics.
        __shared__ unsigned second;
        __syncthreads();
        if(threadIdx.x==0){
            cuda::atomic_ref<unsigned,cuda::thread_scope_system> flag(
                a.arrivals[blockIdx.y*gridDim.x+blockIdx.x]);
            second=flag.fetch_xor(1u,cuda::memory_order_acq_rel);
        }
        __syncthreads();
        if(second){
            for(int p=threadIdx.x*2;p<4096;p+=256) {
                int r=blockIdx.y*64+p/64;
                if(r<a.m) {
                    int idx=r*a.n+blockIdx.x*64+p%64;
                    if constexpr(mode==4) {
                        // Preserve the pre-rounding FP32 sums for RMSNorm.
                        #pragma unroll
                        for(int j=idx;j<idx+2;++j) {
                            float l=float(a.partial[j]), p=float(a.peer_partial[j]);
                            reinterpret_cast<float*>(a.out)[j]=float(a.residual[j])+l+p;
                            reinterpret_cast<float*>(a.peer_out)[j]=float(a.peer_residual[j])+p+l;
                        }
                    } else {
                    reinterpret_cast<uint32_t*>(a.out)[idx/2]=sum2(a.residual+idx,a.partial+idx,a.peer_partial+idx);
                    reinterpret_cast<uint32_t*>(a.peer_out)[idx/2]=sum2(a.peer_residual+idx,a.peer_partial+idx,a.partial+idx);
                    }
                }
            }
        }
    }
}
__global__ void push(Args a){
    int idx=(blockIdx.x*blockDim.x+threadIdx.x)*2;
    if(idx<a.m*a.n) {
        reinterpret_cast<uint32_t*>(a.out)[idx/2]=a.peer_partial
            ?sum2(a.residual+idx,a.partial+idx,a.peer_partial+idx)
            :pack_bf16_pair(float(a.residual[idx])+float(a.partial[idx]),float(a.residual[idx+1])+float(a.partial[idx+1]));
    }
}
}
#if __has_include(<cutlass/gemm/device/gemm.h>)
#include <cutlass/gemm/device/gemm.h>
// Wider tiles for prefill. Convert the accumulator to BF16 before the
// residual, matching the two-kernel path. A zero beta skips C for mode 0.
static int wide_boundary(cudaStream_t stream, boundary::Args a, bool direct) {
    using B=cutlass::bfloat16_t;
    using R=cutlass::layout::RowMajor;
    using C=cutlass::layout::ColumnMajor;
    using Op=cutlass::epilogue::thread::LinearCombination<B,8,float,B>;
    using Gemm=cutlass::gemm::device::Gemm<B,R,B,C,B,R,float,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>,
        cutlass::gemm::GemmShape<16,8,16>,Op,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3>;
    Gemm::Arguments args({a.m,a.n,a.k},{(B*)a.x,a.k},{(B*)a.w,a.k},
        {(B*)a.residual,a.n},{(B*)(direct?a.out:a.partial),a.n},{B(1),B(int(direct))});
    Gemm gemm;
    auto status=gemm(args,nullptr,stream);
    return status==cutlass::Status::kSuccess?0:10000+int(status);
}
#endif
extern "C" int chug_boundary(cudaStream_t stream, boundary::Args a, int mode) {
#if __has_include(<cutlass/gemm/device/gemm.h>)
    if(mode<=1 && a.m>=128 && !a.peer_partial) return wide_boundary(stream,a,mode==1);
#endif
    if(mode==3) boundary::push<<<(a.m*a.n+511)/512,256,0,stream>>>(a);
    else {
        dim3 grid(a.n/64,(a.m+63)/64);
        if(mode==0) boundary::project<0><<<grid,128,0,stream>>>(a);
        else if(mode==1) boundary::project<1><<<grid,128,0,stream>>>(a);
        else if(mode==4) boundary::project<4><<<grid,128,0,stream>>>(a);
        else boundary::project<2><<<grid,128,0,stream>>>(a);
    }
    return cudaGetLastError();
}
extern "C" int chug_native_atomics(int dev,int peer) {
    int supported=0;
    return cudaDeviceGetP2PAttribute(&supported,cudaDevP2PAttrNativeAtomicSupported,dev,peer)==cudaSuccess && supported;
}
