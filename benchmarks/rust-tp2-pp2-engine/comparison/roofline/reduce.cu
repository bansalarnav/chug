// Exercise the actual collective in libchug_cuda on all ranks. Copy traffic
// and NCCL are measured separately in a stream on each GPU.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <cstring>

using bf = __nv_bfloat16;
struct Tp4Reduce {
    int4 *local, *sibling, *partial, *incoming, *remote;
    unsigned *flags, *sibling_flag, *remote_flag;
    int rank, elements, use_dma;
};
extern "C" {
    int ncclCommInitAll(void**,int,const int*);
    int ncclCommDestroy(void*);
    int ncclGroupStart();
    int ncclGroupEnd();
    int ncclAllReduce(const void*,void*,size_t,int,int,void*,cudaStream_t);
    int chug_tp4_reduce(cudaStream_t,Tp4Reduce);
    int chug_tp4_pipeline(cudaStream_t,cudaStream_t,cudaEvent_t,cudaEvent_t,Tp4Reduce,int,bool);
}
#define OK(x) do {int err=(x);if(err){fprintf(stderr,"error %d at %s:%d: %s\n",err,__FILE__,__LINE__,#x);exit(1);}}while(0)
constexpr size_t cap = 1024*5120;
struct Rank {
    void *comm;
    cudaStream_t stream,copies;
    cudaEvent_t start,end,ready,received;
    unsigned *flags;
    int4 *local,*partial,*rx,*ref;
};
Rank r[4];

template<class F> double us(F fn,int reps) {
    double time[7];
    for(int repeat=-1;repeat<7;repeat++) {
        for(int g=0;g<4;g++) {
            OK(cudaSetDevice(g));
            OK(cudaEventRecord(r[g].start,r[g].stream));
        }
        for(int j=0;j<reps;j++) fn();
        for(int g=0;g<4;g++) {
            OK(cudaSetDevice(g));
            OK(cudaEventRecord(r[g].end,r[g].stream));
        }
        double slowest=0;
        for(int g=0;g<4;g++) {
            OK(cudaSetDevice(g));
            OK(cudaEventSynchronize(r[g].end));
            float ms;
            OK(cudaEventElapsedTime(&ms,r[g].start,r[g].end));
            slowest=std::max(slowest,1000.*ms/reps);
        }
        if(repeat>=0) time[repeat]=slowest;
    }
    std::sort(time,time+7);
    return time[3];
}
int main() {
    int devices[]={0,1,2,3}; void *comm[4];
    for(int g=0;g<4;g++) {
        OK(cudaSetDevice(g));
        for(int h=0;h<4;h++) if(h!=g) OK(cudaDeviceEnablePeerAccess(h,0));
        Rank &a=r[g];
        OK(cudaStreamCreateWithFlags(&a.stream,cudaStreamNonBlocking));
        OK(cudaStreamCreateWithFlags(&a.copies,cudaStreamNonBlocking));
        OK(cudaEventCreateWithFlags(&a.ready,cudaEventDisableTiming));
        OK(cudaEventCreateWithFlags(&a.received,cudaEventDisableTiming));
        OK(cudaEventCreate(&a.start)); OK(cudaEventCreate(&a.end));
        OK(cudaMalloc(&a.flags,4*sizeof(unsigned)));
        OK(cudaMemset(a.flags,0,4*sizeof(unsigned)));
        for(auto ptr:{&a.local,&a.partial,&a.rx,&a.ref}) {
            OK(cudaMalloc(ptr,cap*2)); OK(cudaMemset(*ptr,0,cap*2));
        }
        OK(cudaDeviceSynchronize());
    }
    OK(ncclCommInitAll(comm,4,devices));
    puts("elems,rows,tree_us,nccl_us,all_links_us,one_pair_us,nccl_diff,tree_diff,rank_diff,tree_rmse,nccl_rmse");
    std::mt19937 gen(21357);
    int use_dma=std::getenv("REDUCE_DMA") != nullptr;
    int stripes=std::getenv("STRIPES") ? std::atoi(std::getenv("STRIPES")) : 0;
    bool early=std::getenv("EARLY_GATHER") != nullptr;
    std::normal_distribution<float> normal;
    for(int rows:{1,5,16,31,48,85,96,128,192,240,256,512,1024}) {
        int n=rows*5120;
        int generation=0;
        auto tree=[&] {
            size_t offset=(generation++ % 2)*cap/16;
            for(int g=0;g<4;g++) {
                OK(cudaSetDevice(g));
                auto &a=r[g];
                Tp4Reduce args{a.local,r[g^1].local,a.partial,a.rx+offset,r[g^2].rx+offset,
                               a.flags,r[g^1].flags,r[g^2].flags+2,g,n,use_dma};
                if(stripes>0) {
                    OK(chug_tp4_pipeline(a.stream,a.copies,a.ready,a.received,args,stripes,early));
                } else {
                    OK(chug_tp4_reduce(a.stream,args));
                }
            }
        };
        auto nccl=[&] {
            OK(ncclGroupStart());
            for(int g=0;g<4;g++) {
                OK(cudaSetDevice(g));
                OK(ncclAllReduce(r[g].local,r[g].ref,n,9,0,comm[g],r[g].stream));
            }
            OK(ncclGroupEnd());
        };
        auto copy=[&](bool single) {
            for(int g=0;g<4;g++) {
                if(single && g%2) continue;
                OK(cudaSetDevice(g));
                OK(cudaMemcpyPeerAsync(r[g^2].rx,g^2,r[g].local,g,n,r[g].stream));
            }
        };
        int it=std::clamp(4096/rows,6,80);
        double time=us(tree,it);
        double baseline=us(nccl,it);
        double all=us([&]{copy(false);},it);
        double one=us([&]{copy(true);},it);
        // Independent BF16 model for the pairwise sum and FP64 reference.
        std::vector<bf> x[4], gold(n), y(n), nc(n);
        for(int g=0;g<4;g++) {
            x[g].resize(n);
            for(auto &v:x[g]) v=__float2bfloat16(normal(gen));
            OK(cudaSetDevice(g));
            OK(cudaMemcpy(r[g].local,x[g].data(),2*n,cudaMemcpyHostToDevice));
        }
        nccl(); tree();
        for(int g=0;g<4;g++) {OK(cudaSetDevice(g));OK(cudaDeviceSynchronize());}
        double te=0,ne=0;
        int tree_diff=0, nccl_diff=0, rank_diff=0;
        for(int g=0;g<4;g++) {
            OK(cudaSetDevice(g));
            OK(cudaMemcpy(y.data(),r[g].local,2*n,cudaMemcpyDeviceToHost));
            OK(cudaMemcpy(nc.data(),r[g].ref,2*n,cudaMemcpyDeviceToHost));
            for(int i=0;i<n;i++) {
                if(g==0) {
                    auto pair=[&](int j){ return __float2bfloat16(float(x[j][i])+float(x[j+1][i]));};
                    gold[i]=__float2bfloat16(float(pair(0))+float(pair(2)));
                    double ref=double(float(x[0][i]))+float(x[1][i])+float(x[2][i])+float(x[3][i]);
                    te+=std::pow(double(float(y[i]))-ref,2);
                    ne+=std::pow(double(float(nc[i]))-ref,2);
                    tree_diff+=float(gold[i])!=float(y[i]);
                    nccl_diff+=float(nc[i])!=float(y[i]);
                } else rank_diff+=float(gold[i])!=float(y[i]);
            }
            OK(cudaMemset(r[g].local,0,2*n)); OK(cudaDeviceSynchronize());
        }
        printf("%d,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.8f,%.8f\n",n,rows,time,baseline,all,one,
            nccl_diff,tree_diff,rank_diff,std::sqrt(te/n),std::sqrt(ne/n));
        fflush(stdout);
        if(tree_diff || rank_diff) return 2;
    }
    for(int g=0;g<4;g++) {
        OK(cudaSetDevice(g)); OK(ncclCommDestroy(comm[g]));
        OK(cudaStreamDestroy(r[g].copies));
        OK(cudaEventDestroy(r[g].ready)); OK(cudaEventDestroy(r[g].received));
        OK(cudaStreamDestroy(r[g].stream)); OK(cudaEventDestroy(r[g].start)); OK(cudaEventDestroy(r[g].end));
        for(int4 *ptr:{r[g].local,r[g].partial,r[g].rx,r[g].ref}) OK(cudaFree(ptr));
        OK(cudaFree(r[g].flags));
    }
}
