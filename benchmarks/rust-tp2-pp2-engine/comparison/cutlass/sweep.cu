#include <cuda_bf16.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using B=__nv_bfloat16;
extern "C" int tp_project(cudaStream_t,void*,void*,void*,void*,int,int,int,int);
#define CHECK(x) do { int status=(x); if(status){fprintf(stderr,"line %d status %d\n",__LINE__,status);exit(1);} } while(0)
__global__ void init(B* a,int n,int seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        unsigned x=(i+seed)*2654435761u;
        a[i]=float(int((x^(x>>13))%7)-3);
    }
}
// Integer operands keep the reference dot product exact until the BF16 cast.
// Some Lt split-K algorithms round partials before the final reduction.
__global__ void reference(B*a,B*b,B*out,int n,int k) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0;
    for(int j=0;j<k;j++) sum+=float(a[i/n*k+j])*float(b[i%n*k+j]);
    out[i]=sum;
}
__global__ void compare(B*a,B*b,int n,int*bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && float(a[i])!=float(b[i])) atomicAdd(bad,1);
}
int main(){
    constexpr int N=5120, K=12800, M=512, ws=32<<20;
    B *a,*b,*c,*ref,*peer;
    int *bad;
    void *scratch;
    CHECK(cudaSetDevice(1)); CHECK(cudaMalloc(&peer,M*N*2));
    CHECK(cudaSetDevice(0)); CHECK(cudaDeviceEnablePeerAccess(1,0));
    CHECK(cudaMalloc(&a,M*K*2)); CHECK(cudaMalloc(&b,K*N*2));
    CHECK(cudaMalloc(&c,M*N*2)); CHECK(cudaMalloc(&ref,M*N*2));
    CHECK(cudaMalloc(&bad,4)); CHECK(cudaMalloc(&scratch,ws));
    init<<<M*K/256,256>>>(a,M*K,31);
    init<<<K*N/256,256>>>(b,K*N,75);
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&end));
    auto time=[&](auto fn){
        CHECK(fn());
        CHECK(cudaEventRecord(start));
        for(int i=0;i<6;i++) CHECK(fn());
        CHECK(cudaEventRecord(end)); CHECK(cudaEventSynchronize(end));
        float ms; CHECK(cudaEventElapsedTime(&ms,start,end));
        return ms*1000/6;
    };
    cublasLtHandle_t lt;
    CHECK(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t desc;
    CHECK(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t t=CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t workspace=ws;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));
    puts("m,n,k,id,local_us,peer_us");
    for(int m:{8,16,32,48,64,96,128,256,512}) for(int k:{4096,12800}){
        cublasLtMatrixLayout_t x,w,y;
        CHECK(cublasLtMatrixLayoutCreate(&w,CUDA_R_16BF,k,N,k));
        CHECK(cublasLtMatrixLayoutCreate(&x,CUDA_R_16BF,k,m,k));
        CHECK(cublasLtMatrixLayoutCreate(&y,CUDA_R_16BF,N,m,N));
        cublasLtMatmulHeuristicResult_t alg[16];
        int count; float one=1,zero=0,best=1e9;
        CHECK(cublasLtMatmulAlgoGetHeuristic(lt,desc,w,x,y,y,pref,16,alg,&count));
        for(int i=0;i<count;i++){
            auto run=[&]{return cublasLtMatmul(lt,desc,&one,b,w,a,x,&zero,ref,y,ref,y,&alg[i].algo,scratch,ws,0);};
            if(run()==CUBLAS_STATUS_SUCCESS) best=std::min(best,time(run));
        }
        if(best==1e9) return 2;
        reference<<<m*N/256,256>>>(a,b,ref,N,k);
        printf("%d,%d,%d,-1,%.3f,\n",m,N,k,best);
        for(int i=0;i<200;i++){
            auto run=[&](B*p){return tp_project(0,a,b,c,p,m,N,k,i);};
            CHECK(cudaMemset(c,0xff,m*N*2));
            float local=time([&]{return run(nullptr);});
            CHECK(cudaMemset(bad,0,4));
            compare<<<m*N/256,256>>>(ref,c,m*N,bad);
            CHECK(cudaMemset(peer,0xff,m*N*2));
            float stream=time([&]{return run(peer);});
            compare<<<m*N/256,256>>>(ref,peer,m*N,bad);
            int errors; CHECK(cudaMemcpy(&errors,bad,4,cudaMemcpyDeviceToHost));
            if(errors){fprintf(stderr,"bad %d %d %d %d\n",m,k,i,errors);return 3;}
            printf("%d,%d,%d,%d,%.3f,%.3f\n",m,N,k,i,local,stream);
        }
        fflush(stdout);
        cublasLtMatrixLayoutDestroy(w); cublasLtMatrixLayoutDestroy(x); cublasLtMatrixLayoutDestroy(y);
    }
}
