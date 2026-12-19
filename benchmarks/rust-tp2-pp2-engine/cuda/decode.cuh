// Async GQA decode for 128-wide heads. Stage K and V once for a group of Q
// heads. The ordered path retains the old per-key FP32 operations, including
// the XOR reduction order. The striped path is an optional FP32 split across
// subwarps. It changes rounding, and is tested independently.
namespace staged {
using bf16 = __nv_bfloat16;
constexpr int dim = 128;
constexpr int tile = 16;
struct Page {
    bf16 key[tile][dim];
    bf16 value[tile][dim];
};

__device__ __forceinline__ void fetch(bf16 *dst, const bf16 *src, bool valid) {
    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<int Heads>
__device__ __forceinline__ void load_page(Page &page, const bf16 *k, const bf16 *v,
                                          int stride, int begin, int length) {
    #pragma unroll
    for (int i=0; i<tile*16; i+=Heads*32) {
        int vec = i+threadIdx.x;
        int row = vec/16;
        int col = 8*(vec%16);
        bool valid = begin+row < length;
        size_t offset = valid ? size_t(begin+row)*stride+col : 0;
        fetch(&page.key[row][col], k+offset, valid);
        fetch(&page.value[row][col], v+offset, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ float4 read4(const bf16 *x) {
    uint2 u = *reinterpret_cast<const uint2*>(x);
    __nv_bfloat162 a,b;
    memcpy(&a,&u.x,4);
    memcpy(&b,&u.y,4);
    auto p=__bfloat1622float2(a), q=__bfloat1622float2(b);
    return make_float4(p.x,p.y,q.x,q.y);
}
__device__ __forceinline__ float dot4(float4 a,float4 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
}
__device__ __forceinline__ void update(float4 &o, float4 v, float alpha, float p) {
    o.x=o.x*alpha+p*v.x;
    o.y=o.y*alpha+p*v.y;
    o.z=o.z*alpha+p*v.z;
    o.w=o.w*alpha+p*v.w;
}
__device__ __forceinline__ void write4(bf16 *o,float4 v,float inv) {
    uint2 raw=make_uint2(pack_bf16_pair(v.x*inv,v.y*inv),pack_bf16_pair(v.z*inv,v.w*inv));
    *reinterpret_cast<uint2*>(o)=raw;
}

struct Args {
    const bf16 *q, *k, *v;
    const unsigned *positions, *seq;
    bf16 *out;
    int kv_heads, max_len;
    float scale;
};

// Compute consecutive scores concurrently, while preserving the baseline's
// FP32 XOR tree and online softmax order. An eight-lane group starts with
// four columns per lane. Do the first two butterfly steps in registers,
// then shuffle only inside the group. The full warp consumes scores in order.
template<int Heads, int Parallel>
__global__ void ordered(Args a) {
    constexpr int width = 32 / Parallel;
    const int row=blockIdx.x, kv=blockIdx.y, head=threadIdx.x/32;
    const int lane=threadIdx.x%32;
    const int part=lane/width;
    const int col=(lane%width)*4;
    const int stride=a.kv_heads*dim;
    const int length=int(a.positions[row])+1;
    const size_t begin=size_t(a.seq[row])*a.max_len*stride + kv*dim;
    const size_t query=((size_t(row)*a.kv_heads+kv)*Heads+head)*dim;
    __shared__ Page pages[2];
    load_page<Heads>(pages[0],a.k+begin,a.v+begin,stride,0,length);
    const float scale=a.scale*LOG2E;
    float4 q[Parallel];
    #pragma unroll
    for(int i=0;i<Parallel;i++) {
        float4 v=read4(a.q+query+col+i*width*4);
        q[i]=make_float4(v.x*scale,v.y*scale,v.z*scale,v.w*scale);
    }
    float4 out={};
    float high=-1e30f,sum=0;
    for(int t=0;t<length;t+=tile) {
        const int page=(t/tile)&1;
        load_page<Heads>(pages[page^1],a.k+begin,a.v+begin,stride,t+tile,length);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const Page &p=pages[page];
        #pragma unroll
        for(int r=0;r<tile;r+=Parallel) {
            float score[Parallel];
            #pragma unroll
            for(int i=0;i<Parallel;i++)
                score[i]=dot4(q[i],read4(p.key[r+part]+col+i*width*4));
            #pragma unroll
            for(int hop=Parallel/2;hop>0;hop/=2) {
                #pragma unroll
                for(int i=0;i<hop;i++) score[i]+=score[i+hop];
            }
            float dot=score[0];
            #pragma unroll
            for(int bit=width/2;bit;bit>>=1)
                dot+=__shfl_xor_sync(0xffffffff,dot,bit);
            #pragma unroll
            for(int i=0;i<Parallel;i++) {
                float x=__shfl_sync(0xffffffff,dot,i*width);
                bool valid=t+r+i<length;
                float next=valid?fmaxf(high,x):high;
                float alpha=exp2f(high-next);
                float prob=valid?exp2f(x-next):0.f;
                update(out,read4(p.value[r+i]+lane*4),alpha,prob);
                sum=sum*alpha+prob;
                high=next;
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    write4(a.out+query+lane*4,out,1.f/sum);
}

template<int Heads, int Parts>
__global__ void decode(Args a) {
    // With Parts=1, one full warp covers each head. For Parts=4, each
    // 8-lane subwarp handles every fourth key of the same head.
    constexpr int width = 32/Parts;
    const int row=blockIdx.x, kv=blockIdx.y, head=threadIdx.x/32;
    const int part=(threadIdx.x%32)/width;
    const int d=(threadIdx.x%width)*4;
    const int stride=a.kv_heads*dim;
    const int length=int(a.positions[row])+1;
    const size_t start=size_t(a.seq[row])*a.max_len*stride + kv*dim;
    const size_t query=((size_t(row)*a.kv_heads+kv)*Heads+head)*dim+d;
    __shared__ Page pages[2];
    load_page<Heads>(pages[0],a.k+start,a.v+start,stride,0,length);
    float4 q[Parts],out[Parts]={};
    const float s=a.scale*LOG2E;
    #pragma unroll
    for (int j=0;j<Parts;++j) {
        auto x=read4(a.q+query+j*width*4);
        q[j]=make_float4(x.x*s,x.y*s,x.z*s,x.w*s);
    }
    float high=-1e30f, sum=0;
    const int count=(length+tile-1)/tile;
    for(int t=0;t<count;++t) {
        // The tail is a zero-fill group. Each iteration waits only for the
        // page being read, and drains the last copy before block exit.
        load_page<Heads>(pages[(t+1)&1],a.k+start,a.v+start,stride,(t+1)*tile,length);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const Page &p=pages[t&1];
        #pragma unroll
        for(int r=0;r<tile;r+=Parts) {
            int idx=r+part;
            float dot=0;
            #pragma unroll
            for(int j=0;j<Parts;++j)
                dot += dot4(q[j],read4(p.key[idx]+d+j*width*4));
            #pragma unroll
            for(int bit=width/2;bit;bit>>=1)
                dot+=__shfl_xor_sync(0xffffffff,dot,bit);
            bool valid=t*tile+idx<length;
            float next=valid?fmaxf(high,dot):high;
            float alpha=exp2f(high-next);
            float prob=valid?exp2f(dot-next):0.f;
            #pragma unroll
            for(int j=0;j<Parts;++j)
                update(out[j],read4(p.value[idx]+d+j*width*4),alpha,prob);
            sum=sum*alpha+prob;
            high=next;
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr(Parts>1) {
        float maxval=high;
        #pragma unroll
        for(int bit=width;bit<32;bit*=2)
            maxval=fmaxf(maxval,__shfl_xor_sync(0xffffffff,maxval,bit));
        float f=exp2f(high-maxval);
        sum*=f;
        #pragma unroll
        for(int j=0;j<Parts;++j) {
            out[j].x*=f; out[j].y*=f; out[j].z*=f; out[j].w*=f;
        }
        #pragma unroll
        for(int bit=width;bit<32;bit*=2) {
            sum+=__shfl_xor_sync(0xffffffff,sum,bit);
            #pragma unroll
            for(int j=0;j<Parts;++j) {
                out[j].x+=__shfl_xor_sync(0xffffffff,out[j].x,bit);
                out[j].y+=__shfl_xor_sync(0xffffffff,out[j].y,bit);
                out[j].z+=__shfl_xor_sync(0xffffffff,out[j].z,bit);
                out[j].w+=__shfl_xor_sync(0xffffffff,out[j].w,bit);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<Parts;++j) if (j==part)
        write4(a.out+query+j*width*4,out[j],1.f/sum);
}
}

extern "C" int chug_staged_decode(cudaStream_t stream, const void *q, const void *k,
    const void *v, const unsigned *positions,const unsigned *seq,void *o,
    int rows,int q_heads,int kv_heads,int max_len,float scale,int parts) {
    using namespace staged;
    Args a{static_cast<const bf16*>(q),static_cast<const bf16*>(k),
           static_cast<const bf16*>(v),positions,seq,static_cast<bf16*>(o),
           kv_heads,max_len,scale};
    dim3 grid(rows,kv_heads);
    if(q_heads==8*kv_heads && parts==1) decode<8,1><<<grid,256,0,stream>>>(a);
    else if(q_heads==4*kv_heads && parts==1) decode<4,1><<<grid,128,0,stream>>>(a);
    else if(q_heads==8*kv_heads && parts==4) decode<8,4><<<grid,256,0,stream>>>(a);
    else if(q_heads==4*kv_heads && parts==4) decode<4,4><<<grid,128,0,stream>>>(a);
    else if(q_heads==8*kv_heads && parts==2) ordered<8,2><<<grid,256,0,stream>>>(a);
    else if(q_heads==4*kv_heads && parts==2) ordered<4,2><<<grid,128,0,stream>>>(a);
    else if(q_heads==8*kv_heads && parts==8) ordered<8,4><<<grid,256,0,stream>>>(a);
    else if(q_heads==4*kv_heads && parts==8) ordered<4,4><<<grid,128,0,stream>>>(a);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
