// Standalone tests, including uneven lengths and a nonidentity sequence map.
// Link to the same shared object as the engine.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
using bf = __nv_bfloat16;
#define CHECK(x) do { int err=(x); if (err) {fprintf(stderr,"error %d at %s:%d\n",err,__FILE__,__LINE__);exit(1);} }while(0)
#define ARGS cudaStream_t,const void*,const void*,const void*,const unsigned*,const unsigned*,void*,int,int,int,int,float
extern "C" int chug_staged_decode(ARGS,int);
extern "C" int chug_flash_decode_gqa_bf16_hd128(ARGS);

__global__ void init(bf *out,size_t n,unsigned seed) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        unsigned u=unsigned(i)+seed;
        u^=u>>16; u*=0x7feb352du; u^=u>>15; u*=0x846ca68bu; u^=u>>16;
        out[i]=__float2bfloat16(float(int(u))/1073741824.f);
    }
}
template<class T> T* alloc(size_t n) {
    T* a; CHECK(cudaMalloc(&a,n*sizeof(T)));
    return a;
}
template<class T> std::vector<T> host(const T *x, size_t n) {
    std::vector<T> out(n); CHECK(cudaMemcpy(out.data(),x,n*sizeof(T),cudaMemcpyDeviceToHost));
    return out;
}
template<class F> double median_us(F launch,int n) {
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    for(int i=0;i<4;i++) launch();
    double samples[7];
    for(auto &val:samples) {
        CHECK(cudaEventRecord(a));
        for(int i=0;i<n;i++) launch();
        CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
        float ms; CHECK(cudaEventElapsedTime(&ms,a,b));
        val=1000.*ms/n;
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    std::sort(samples,samples+7);
    return samples[3];
}
void one(int m,int groups,int kv,int L,bool jagged) {
    size_t D=128,qh=groups*kv,nq=m*qh*D,nk=m*kv*L*D;
    auto k=alloc<bf>(nk),v=alloc<bf>(nk),q=alloc<bf>(nq),o=alloc<bf>(nq);
    auto seq=alloc<unsigned>(m),pos=alloc<unsigned>(m);
    init<<<2048,256>>>(q,nq,364); init<<<2048,256>>>(k,nk,5363); init<<<2048,256>>>(v,nk,8347851);
    std::vector<unsigned> sid(m),p(m);
    size_t positions=0;
    for(int r=0;r<m;r++) {
        sid[r]=m-1-r;
        p[r]=jagged?(r*197+17)%L:L-1;
        positions += p[r]+1;
    }
    CHECK(cudaMemcpy(seq,sid.data(),4*m,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(pos,p.data(),4*m,cudaMemcpyHostToDevice));
    const float scale=1.f/std::sqrt(128.f);
    // Independent double reference for one head of one (possibly long) row.
    const int row=m-1;
    auto q0=host(q+row*qh*D,D),k0=host(k,kv*D*(p[row]+1)),v0=host(v,k0.size());
    double ref[128]={},sum=0;
    for(unsigned i=0;i<=p[row];i++) {
        double dot=0;
        for(int d=0;d<128;d++) dot+=double(float(q0[d]))*float(k0[i*kv*D+d]);
        double weight=std::exp(scale*dot);
        sum+=weight;
        for(int d=0;d<128;d++) ref[d]+=float(v0[i*kv*D+d])*weight;
    }
    for(double &d:ref) d/=sum;
    std::vector<bf> baseline;
    for(int parts:{0,1,4,2,8}) {
        auto launch=[&](){
            if(parts) { CHECK(chug_staged_decode(0,q,k,v,pos,seq,o,m,qh,kv,L,scale,parts)); }
            else { CHECK(chug_flash_decode_gqa_bf16_hd128(0,q,k,v,pos,seq,o,m,qh,kv,L,scale)); }
        };
        CHECK(cudaMemset(o,0xff,2*nq));
        double us=median_us(launch,std::clamp(int(1000000/(m*kv*L)),3,40));
        auto y=host(o,nq);
        if(!parts) baseline=y;
        size_t diff=0;
        double delta=0,error=0;
        for(size_t i=0;i<nq;i++) {
            if (!std::isfinite(float(y[i]))) exit(3);
            diff+=float(y[i])!=float(baseline[i]);
            delta=std::max(delta,std::abs(double(float(y[i]))-float(baseline[i])));
        }
        for(int d=0;d<128;d++) error=std::max(error,std::abs(float(y[row*qh*D+d])-ref[d]));
        printf("%d,%d,%d,%d,%d,%d,%.5f,%.5f,%zu,%zu,%.9g,%.9g\n",
           m,groups,kv,L,jagged,parts,us,4.*positions*kv*D/(1000.*us),diff,nq,delta,error);
        if (error>0.01) exit(4);
    }
    for(void *x:{(void*)k,(void*)v,(void*)q,(void*)o,(void*)pos,(void*)seq}) CHECK(cudaFree(x));
    fflush(stdout);
}
// Use reversed KV slots, continuation chunks, tiny decode spans, and enough
// sequences to cross a 32-span launch boundary. Compare every BF16 value.
struct PrefillSpan { int offset, seq, position, length; };
extern "C" int chug_flash_attn_prefill_bf16_hd128(
    void*,const void*,const void*,const void*,void*,int,int,int,int,int,int,int,int,float);
extern "C" int chug_packed_prefill(
    void*,const void*,const void*,const void*,void*,const PrefillSpan*,int,int,int,int,float);

void packed(int sequences,int group,bool mixed) {
    constexpr int dim=128,kv=2,len=317;
    const int heads=kv*group;
    const int lengths[]={1,2,17,31,32,48,63,64,65,79,128,137};
    std::vector<PrefillSpan> spans;
    int m=0;
    for(int i=0;i<sequences;i++) {
        int n=(mixed && i<sequences*3/4)?1:lengths[i%12];
        int pos=(i*47+19)%(len-n+1);
        spans.push_back({m,sequences-1-i,pos,n});
        m+=n;
    }
    const size_t nq=size_t(m)*heads*dim,nk=size_t(sequences)*kv*dim*len;
    auto x=alloc<bf>(nq),k=alloc<bf>(nk),v=alloc<bf>(nk),y=alloc<bf>(nq);
    init<<<2048,256>>>(x,nq,90217); init<<<2048,256>>>(k,nk,118); init<<<2048,256>>>(v,nk,74645);
    const float scale=1.f/std::sqrt(128.f);
    auto normal=[&](){
        for(const auto &a:spans)
            CHECK(chug_flash_attn_prefill_bf16_hd128(0,x,k,v,y,a.offset,a.position,
                a.length,a.position+a.length,a.seq,heads,kv,len,scale));
    };
    auto batch=[&](){
        CHECK(chug_packed_prefill(0,x,k,v,y,spans.data(),sequences,heads,kv,len,scale));
    };
    CHECK(cudaMemset(y,0xff,nq*2));
    const double base=median_us(normal,6);
    const auto gold=host(y,nq);
    CHECK(cudaMemset(y,0xff,nq*2));
    const double fused=median_us(batch,6);
    const auto result=host(y,nq);
    size_t diff=0;
    for(size_t i=0;i<nq;i++) {
        if(!std::isfinite(float(result[i])) || !std::isfinite(float(gold[i]))) exit(3);
        diff+=float(result[i])!=float(gold[i]);
    }
    // Independent, causal FP64 reference for the last query in each span.
    const auto q=host(x,nq),keys=host(k,nk),values=host(v,nk);
    double worst=0;
    for(const auto &s:spans) {
        const size_t head=(s.seq+5)%heads;
        const size_t offset=((s.offset+s.length-1)*heads+head)*dim;
        double total=0,acc[dim]={};
        for(int t=0;t<s.position+s.length;t++) {
            const size_t start=((s.seq*len+t)*kv+head/group)*dim;
            double dot=0;
            for(int d=0;d<dim;d++) dot+=double(float(q[offset+d]))*float(keys[start+d]);
            const double p=std::exp(dot*scale);
            total+=p;
            for(int d=0;d<dim;d++) acc[d]+=p*float(values[start+d]);
        }
        for(int d=0;d<dim;d++)
            worst=std::max(worst,std::abs(acc[d]/total-float(result[offset+d])));
    }
    printf("%d,%d,%d,%d,%.5f,%.5f,%zu,%zu,%.9g\n",
        sequences,m,group,int(mixed),base,fused,nq,diff,worst);
    fflush(stdout);
    if(diff || worst>0.025) exit(6);
    CHECK(cudaFree(x)); CHECK(cudaFree(k)); CHECK(cudaFree(v)); CHECK(cudaFree(y));
}

int check_packed() {
    puts("sequences,rows,group,mixed,base_us,packed_us,elements,diff,max_abs_vs_fp64");
    for(int group:{2,4,8}) for(int sequences:{1,3,9,31,32,33,69})
        for(bool mixed:{false,true}) packed(sequences,group,mixed);
    return 0;
}

int main(int argc,char**argv){
    if(argc==2 && !std::strcmp(argv[1],"--packed")) return check_packed();
    if(argc!=1) return 2;
    puts("rows,group,kv_heads,context,ragged,parts,us,useful_GBs,diff,elements,max_abs_delta,max_abs_vs_fp64");
    for(int g:{4,8}) {
        for(int L:{1,15,16,17,97,134,511,1025,4093}) one(19,g,4,L,true);
        for(int L:{128,193,512,1024,2048}) {
            one(24,g,8,L,false);
            one(48,g,4,L,false);
            one(96,g,2,L,false);
            one(96,g,4,L,false);
        }
        one(7,g,4,8192,false);
        one(1,g,2,2049,false);
    }
}
