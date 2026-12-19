// Hierarchical BF16 all-reduce for two fast pairs. Rank r exchanges half of
// the matrix with r^2. No cross-pair remote reads on the projection path.
//
// Each direction has a single writer. The release/acquire doorbell works on
// peers without native remote atomics. Use separate counters for the two links.
// Enqueue reductions in the same order across ranks. Use at least two
// receive slots in rotation: one cross-pair rendezvous between receives
// prevents a fast sender from overwriting an unconsumed buffer. The engine
// alternates attention and MLP slots and disjoint rows within each slot.
struct Tp4Reduce {
    int4 *local, *sibling, *partial, *incoming, *remote;
    unsigned *flags, *sibling_flag, *remote_flag;
    int rank, elements, use_dma;
};

__global__ void tp4_arrive(unsigned *local, unsigned *peer) {
    unsigned generation = local[1] + 1;
    local[1] = generation;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer), "r"(generation) : "memory");
    unsigned seen;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local) : "memory");
    } while (static_cast<int>(seen - generation) < 0);
}

__device__ __forceinline__ int4 tp4_add(int4 a, int4 b) {
    int4 sum;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        __nv_bfloat162 x, y;
        memcpy(&x, reinterpret_cast<char*>(&a)+4*i, 4);
        memcpy(&y, reinterpret_cast<char*>(&b)+4*i, 4);
        __nv_bfloat162 s = __hadd2(x, y);
        memcpy(reinterpret_cast<char*>(&sum)+4*i, &s, 4);
    }
    return sum;
}

template<bool Push>
__global__ void tp4_scatter(Tp4Reduce r) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int count = r.elements/16;
    if (i >= count) return;
    int j = i + (r.rank & 1)*count;
    int4 pair = tp4_add(r.local[j], r.sibling[j]);
    r.partial[i] = pair;
    if constexpr(Push) r.remote[i] = pair;
}
__global__ void tp4_gather(Tp4Reduce r) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int count = r.elements/16;
    if (i >= count) return;
    int j = i + (r.rank & 1)*count;
    int4 sum = tp4_add(r.partial[i], r.incoming[i]);
    // Only this rank reads either input at j in scatter. Its scatter has
    // completed, so both in-place stores are safe even with skewed peers.
    r.local[j] = sum;
    r.sibling[j] = sum;
}
extern "C" int chug_tp4_reduce(cudaStream_t stream, Tp4Reduce r) {
    if (r.elements <= 0 || r.elements % 16) return cudaErrorInvalidValue;
    int blocks = (r.elements/16 + 127)/128;
    tp4_arrive<<<1,1,0,stream>>>(r.flags, r.sibling_flag);
    if (r.use_dma) {
        tp4_scatter<false><<<blocks,128,0,stream>>>(r);
        // UVA with peer access enabled. Only half the tensor crosses this
        // link. No compute blocks are needed while the copy engine runs.
        auto rc = cudaMemcpyAsync(r.remote, r.partial, r.elements, cudaMemcpyDeviceToDevice, stream);
        if (rc != cudaSuccess) return rc;
    } else {
        tp4_scatter<true><<<blocks,128,0,stream>>>(r);
    }
    tp4_arrive<<<1,1,0,stream>>>(r.flags+2, r.remote_flag);
    tp4_gather<<<blocks,128,0,stream>>>(r);
    tp4_arrive<<<1,1,0,stream>>>(r.flags, r.sibling_flag);
    return cudaGetLastError();
}

// Small batches consume two BF16 pair sums separately in the residual
// kernel. A four-way BF16 sum here would add a rounding operation. Keep
// both vectors intact and change only the way the remote pair arrives.
template<int Mode>
__global__ void tp4_send_pair(Tp4Reduce r) {
    const int count = r.elements / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int4 p = tp4_add(r.local[i], r.sibling[i]);
    r.partial[i] = p;
    if constexpr (Mode == 2) r.remote[i] = p;
    if constexpr (Mode == 3) {
        if ((i >= count/2) == (r.rank & 1)) r.remote[i] = p;
    }
}

// Each partner owns exactly half of both receive buffers. This copy only
// starts after its corresponding PCIe writes have become visible.
__global__ void tp4_share_half(Tp4Reduce r, int4 *near_receive) {
    int half_count = r.elements / 16;
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= half_count) return;
    int j = i + (r.rank & 1) * half_count;
    near_receive[j] = r.incoming[j];
}

extern "C" int chug_tp4_pairs(cudaStream_t stream, Tp4Reduce r, int4 *near_receive, int mode) {
    if (r.elements <= 0 || r.elements % 16 || mode < 1 || mode > 3)
        return cudaErrorInvalidValue;
    const int blocks = (r.elements/8 + 127)/128;
    tp4_arrive<<<1,1,0,stream>>>(r.flags, r.sibling_flag);
    if (mode==1) tp4_send_pair<1><<<blocks,128,0,stream>>>(r);
    if (mode==2) tp4_send_pair<2><<<blocks,128,0,stream>>>(r);
    if (mode==3) tp4_send_pair<3><<<blocks,128,0,stream>>>(r);
    tp4_arrive<<<1,1,0,stream>>>(r.flags+2, r.remote_flag);
    if (mode==3) {
        tp4_share_half<<<(blocks+1)/2,128,0,stream>>>(r,near_receive);
        tp4_arrive<<<1,1,0,stream>>>(r.flags, r.sibling_flag);
    }
    return cudaGetLastError();
}

// Stream the NVLink reduction into PCIe DMA without slicing the GEMM. The
// caller owns a nonblocking copy stream and two reusable, timing-disabled
// events on this device. Each wait snapshots the previous event record.
// Copy destinations are disjoint for every stripe and receive generation.
extern "C" int chug_tp4_pipeline(
    cudaStream_t work, cudaStream_t copies, cudaEvent_t ready, cudaEvent_t received,
    Tp4Reduce r, int stripes, bool early_gather) {
    if (r.elements <= 0 || r.elements % 16 || stripes < 1 ||
        stripes > r.elements/16 || work == copies)
        return cudaErrorInvalidValue;
    const int count = r.elements / 16; // 16-byte vectors per rank
    const int side = (r.rank & 1) * count;
    auto stripe = [=](int part) {
        int start = int((long long)count*part/stripes);
        int len = int((long long)count*(part+1)/stripes) - start;
        Tp4Reduce s = r;
        // Pointers include the ownership offset, so each stripe uses
        // the first half of a logical reduced tensor.
        s.local += side+start;
        s.sibling += side+start;
        s.partial += start;
        s.incoming += start;
        s.remote += start;
        s.rank = 0;
        s.elements = len*16;
        return s;
    };
    tp4_arrive<<<1,1,0,work>>>(r.flags, r.sibling_flag);
    // During copy(i), enqueue scatter(i+1) then consume stripe i-1. Even
    // when the original GEMM runs on a third stream there is no device-wide
    // synchronization, and work joins the last branch before returning.
    #define TP4_CALL(x) do { auto rc=(x); if (rc != cudaSuccess) return rc; } while (0)
    for (int i=0; i<stripes; i++) {
        auto s = stripe(i);
        tp4_scatter<false><<<(s.elements/16+127)/128,128,0,work>>>(s);
        TP4_CALL(cudaEventRecord(ready, work));
        TP4_CALL(cudaStreamWaitEvent(copies,ready,0));
        TP4_CALL(cudaMemcpyAsync(s.remote,s.partial,s.elements,cudaMemcpyDeviceToDevice,copies));
        if (early_gather) {
            // The event wait for the previous receive must be enqueued
            // before this stream re-records the same event.
            if (i > 0) {
                auto prev = stripe(i-1);
                TP4_CALL(cudaStreamWaitEvent(work,received,0));
                tp4_gather<<<(prev.elements/16+127)/128,128,0,work>>>(prev);
            }
            tp4_arrive<<<1,1,0,copies>>>(r.flags+2,r.remote_flag);
            TP4_CALL(cudaEventRecord(received,copies));
        }
    }
    if (!early_gather) {
        tp4_arrive<<<1,1,0,copies>>>(r.flags+2,r.remote_flag);
        TP4_CALL(cudaEventRecord(received,copies));
    }
    TP4_CALL(cudaStreamWaitEvent(work,received,0));
    auto tail = early_gather ? stripe(stripes-1) : r;
    tp4_gather<<<(tail.elements/16+127)/128,128,0,work>>>(tail);
    tp4_arrive<<<1,1,0,work>>>(r.flags, r.sibling_flag);
    #undef TP4_CALL
    return cudaGetLastError();
}
