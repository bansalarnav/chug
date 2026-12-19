// Standalone probes. CUDA events exclude allocation, setup and host submission.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define OK(expr) do { int err=(expr); if (err) { fprintf(stderr, "%s returned %d at %d\n", #expr, err, __LINE__); exit(2); } } while(0)
constexpr size_t MiB = 1 << 20;
constexpr int threads = 256;

__global__ void read_mem(const uint4 *x, size_t n, unsigned *y) {
    unsigned sum = 0;
    #pragma unroll 8
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        uint4 v=x[i];
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    y[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}

__global__ void tensor(float *y,int iters) {
    float c[8][4]={};
    unsigned a=0x3e803f00u+threadIdx.x, b=0x3f303f00u+threadIdx.x;
    for(int i=0;i<iters;i++) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            float *d=c[j];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
             "{%0,%1,%2,%3},{%4,%5,%4,%5},{%5,%4},{%0,%1,%2,%3};"
             :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a),"r"(b));
        }
    }
    float s=0;
    for(int j=0;j<8;j++) for(int i=0;i<4;i++) s+=c[j][i];
    y[blockIdx.x*blockDim.x+threadIdx.x]=s;
}

template<class Fn>
void run(int dev,int other,const char *kind,size_t units,int reps,Fn launch) {
    cudaEvent_t a,b;
    OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b));
    for(int k=0;k<3;k++) launch();
    OK(cudaDeviceSynchronize());
    for(int i=0;i<7;i++) {
        OK(cudaEventRecord(a));
        for(int r=0;r<reps;r++) launch();
        OK(cudaEventRecord(b)); OK(cudaEventSynchronize(b));
        float ms;
        OK(cudaEventElapsedTime(&ms,a,b));
        double us=1000.*ms/reps;
        printf("%s,%d,%d,%zu,%d,%.5f,%.4f\n",kind,dev,other,units,i,us,units/us/1000.);
    }
    OK(cudaEventDestroy(a)); OK(cudaEventDestroy(b));
}
int main() {
    puts("test,gpu,other,bytes_or_flop,trial,us,GBs_or_GFLOPs");
    void *p[4];
    for(int gpu=0;gpu<4;gpu++) {
        OK(cudaSetDevice(gpu));
        OK(cudaMalloc(&p[gpu],512*MiB)); OK(cudaMemset(p[gpu],0x3c,512*MiB));
        OK(cudaDeviceSynchronize());
    }
    for(int gpu=0;gpu<4;gpu++) {
        OK(cudaSetDevice(gpu));
        cudaDeviceProp prop;
        OK(cudaGetDeviceProperties(&prop,gpu));
        const int blocks = prop.multiProcessorCount * 12;
        void *buf; OK(cudaMalloc(&buf,512*MiB));
        OK(cudaMemset(buf,0x3d,512*MiB));
        cublasHandle_t h; OK(cublasCreate(&h));
        const float one=1,zero=0;
        auto gemm=[&] {
            OK(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,8192,4096,8192,&one,
                p[gpu],CUDA_R_16BF,8192,(char*)p[gpu]+256*MiB,CUDA_R_16BF,8192,&zero,
                buf,CUDA_R_16BF,8192,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        run(gpu,gpu,"gemm",2ull*8192*4096*8192,5,gemm);
        constexpr int loops=1536;
        run(gpu,gpu,"mma",1ull*blocks*(threads/32)*loops*8*4096,6,[&]{
            tensor<<<blocks,threads>>>((float*)buf,loops);
        });
        run(gpu,gpu,"read",512*MiB,16,[&]{
            read_mem<<<blocks,threads>>>((uint4*)p[gpu],512*MiB/16,(unsigned*)buf);
        });
        run(gpu,gpu,"copy",1024*MiB,10,[&]{
            OK(cudaMemcpyAsync(buf,p[gpu],512*MiB,cudaMemcpyDeviceToDevice));
        });
        for(int to=0;to<4;to++) if(to!=gpu) {
            OK(cudaDeviceEnablePeerAccess(to,0));
            for(int m:{1,24,48,96,192,512,2048}) {
                size_t n=m*5120*2;
                run(gpu,to,"peer",n,std::max(4,4096/m),[&]{
                    OK(cudaMemcpyPeerAsync(p[to],to,p[gpu],gpu,n));
                });
            }
        }
        OK(cublasDestroy(h));
        OK(cudaFree(buf)); fflush(stdout);
    }
}
