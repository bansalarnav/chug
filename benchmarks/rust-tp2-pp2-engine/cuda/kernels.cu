// High-performance Ampere (SM86) BF16 CUDA kernels for chug TP2+PP2 engine:
// 1. flash_attn_prefill_bf16: Tiled FlashAttention-2 using mma.sync.aligned.m16n8k16
//    with online FP32 softmax, zero SxS global memory, causal block skipping, and GQA.
// 2. flash_decode_gqa_bf16: 128-bit vectorized GQA-grouped decode attention with
//    shared-memory KV staging (reads KV once per GQA group) + FlashDecoding split-KV.
// 3. bf16_gemv_small_m: 128-bit vectorized multi-row GEMV for m=1..8.
// 4. p2p_add2_rmsnorm_vec8: 128-bit vectorized 2-GPU NVLink P2P AllReduce + Residual + RMSNorm.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

static constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t pack_bf16_pair(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// ============================================================================
// 1. FlashAttention-2 Prefill Kernel (HeadDim = 128, Br = 64, Bc = 32, 4 warps)
// ============================================================================
// Layouts:
//   Q: [total_m, n_q_local, 128] (BF16) -> slice starting at q_tok_off
//   K: [max_seqs, max_seq_len, n_kv_local, 128] (BF16) -> seq_id
//   V: [max_seqs, max_seq_len, n_kv_local, 128] (BF16) -> seq_id
//   O: [total_m, n_q_local, 128] (BF16) -> slice starting at q_tok_off
// A launch can cover multiple independent sequences. The CUDA driver copies
// the small span table into the kernel argument block synchronously, so there
// is no device allocation or asynchronous host-buffer lifetime to manage.
struct PrefillSpan { int offset, seq, position, length; };
struct PrefillBatch { PrefillSpan spans[32]; };
struct SingleSpan {};
template<typename Batch>
__global__ void __launch_bounds__(128, 2)
flash_attn_prefill_bf16_hd128_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ o_ptr,
    int q_tok_off,
    int q_pos0,
    int q_len,
    int kv_len,
    int seq_id,
    int n_q_local,
    int n_kv_local,
    int max_seq_len,
    float scale,
    Batch batch
) {
    constexpr int BR = 64;
    if constexpr (sizeof(Batch) > 1) {
        const auto& span = batch.spans[blockIdx.z];
        q_tok_off = span.offset;
        q_pos0 = span.position;
        seq_id = span.seq;
        q_len = span.length;
        kv_len = q_pos0 + q_len;
        if (blockIdx.x * BR >= q_len) return;
    }
    constexpr int BC = 32;
    constexpr int HD = 128;
    constexpr int STRIDE = HD + 8; // +8 bf16 padding eliminates shared-mem bank conflicts

    __shared__ __nv_bfloat16 sK[BC][STRIDE];
    __shared__ __nv_bfloat16 sV[BC][STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;      // 0..7
    const int tid_in_group = lane & 3;   // 0..3

    const int q_block_start = blockIdx.x * BR;
    const int qh = blockIdx.y;
    const int group_size = n_q_local / n_kv_local;
    const int kvh = qh / group_size;

    const int warp_q_start = q_block_start + warp_id * 16;
    const int q_row0 = warp_q_start + group_id;
    const int q_row1 = warp_q_start + group_id + 8;

    const int q_stride_tok = n_q_local * HD;
    const int kv_stride_tok = n_kv_local * HD;
    const size_t kv_seq_base = (size_t)seq_id * (size_t)max_seq_len * (size_t)kv_stride_tok + (size_t)kvh * HD;

    // Load Q[16, 128] for this warp directly into registers (32 u32 regs/thread).
    // q_frag[kt][0..3] holds the m16n8k16 A-fragment for k-slice kt*16 .. kt*16+15.
    uint32_t q_frag[8][4];
    const __nv_bfloat16* q0_base = (q_row0 < q_len)
        ? (q_ptr + (size_t)(q_tok_off + q_row0) * q_stride_tok + (size_t)qh * HD)
        : nullptr;
    const __nv_bfloat16* q1_base = (q_row1 < q_len)
        ? (q_ptr + (size_t)(q_tok_off + q_row1) * q_stride_tok + (size_t)qh * HD)
        : nullptr;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int c0 = kt * 16 + tid_in_group * 2;
        const int c1 = c0 + 8;
        if (q0_base) {
            q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(q0_base + c0);
            q_frag[kt][2] = *reinterpret_cast<const uint32_t*>(q0_base + c1);
        } else {
            q_frag[kt][0] = 0;
            q_frag[kt][2] = 0;
        }
        if (q1_base) {
            q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(q1_base + c0);
            q_frag[kt][3] = *reinterpret_cast<const uint32_t*>(q1_base + c1);
        } else {
            q_frag[kt][1] = 0;
            q_frag[kt][3] = 0;
        }
    }

    // Online softmax state and output accumulator O[16, 128] in FP32 registers.
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.0f;
        acc_o[dt][1] = 0.0f;
        acc_o[dt][2] = 0.0f;
        acc_o[dt][3] = 0.0f;
    }

    // Causal upper bound for the entire 64-row Q block.
    const int block_q_end = min(q_block_start + BR, q_len);
    const int max_kv_pos = min(kv_len, q_pos0 + block_q_end);
    const int q_pos_row0 = q_pos0 + q_row0;
    const int q_pos_row1 = q_pos0 + q_row1;
    const float scale_log2e = scale * LOG2E;

    // 128 threads cooperatively load [BC=32, HD=128] (4096 bf16 = 512 int4) -> 4 int4/thread.
    for (int kv_start = 0; kv_start < max_kv_pos; kv_start += BC) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int vec_idx = tid + i * 128; // 0..511
            const int r = vec_idx >> 4;        // 0..31
            const int c = (vec_idx & 15) << 3; // 0, 8, ..., 120
            const int kv_pos = kv_start + r;
            if (kv_pos < kv_len) {
                const size_t off = kv_seq_base + (size_t)kv_pos * kv_stride_tok + c;
                *reinterpret_cast<int4*>(&sK[r][c]) = __ldg(reinterpret_cast<const int4*>(k_cache + off));
                *reinterpret_cast<int4*>(&sV[r][c]) = __ldg(reinterpret_cast<const int4*>(v_cache + off));
            } else {
                const int4 z = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sK[r][c]) = z;
                *reinterpret_cast<int4*>(&sV[r][c]) = z;
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via mma.sync.m16n8k16
        float acc_s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc_s[nt][0] = 0.0f;
            acc_s[nt][1] = 0.0f;
            acc_s[nt][2] = 0.0f;
            acc_s[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int c0 = kt * 16 + tid_in_group * 2;
            const int c1 = c0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][c0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][c1]);
                mma_m16n8k16_bf16(
                    acc_s[nt][0], acc_s[nt][1], acc_s[nt][2], acc_s[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    b0, b1,
                    acc_s[nt][0], acc_s[nt][1], acc_s[nt][2], acc_s[nt][3]
                );
            }
        }

        // 2. Causal masking + online softmax in FP32 registers (using exp2f).
        const bool need_mask = (kv_start + BC > q_pos0 + warp_q_start) || (kv_start + BC > kv_len);
        float row0_max = -1e30f;
        float row1_max = -1e30f;

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kv_start + nt * 8 + tid_in_group * 2;
            const int col1 = col0 + 1;
            float s00 = acc_s[nt][0] * scale_log2e;
            float s01 = acc_s[nt][1] * scale_log2e;
            float s10 = acc_s[nt][2] * scale_log2e;
            float s11 = acc_s[nt][3] * scale_log2e;
            if (need_mask) {
                if (col0 > q_pos_row0 || col0 >= kv_len) s00 = -1e30f;
                if (col1 > q_pos_row0 || col1 >= kv_len) s01 = -1e30f;
                if (col0 > q_pos_row1 || col0 >= kv_len) s10 = -1e30f;
                if (col1 > q_pos_row1 || col1 >= kv_len) s11 = -1e30f;
            }
            acc_s[nt][0] = s00;
            acc_s[nt][1] = s01;
            acc_s[nt][2] = s10;
            acc_s[nt][3] = s11;
            row0_max = fmaxf(row0_max, fmaxf(s00, s01));
            row1_max = fmaxf(row1_max, fmaxf(s10, s11));
        }

        // Reduce max across the 4 threads sharing each row (tid_in_group = 0..3)
        row0_max = fmaxf(row0_max, __shfl_xor_sync(0xffffffff, row0_max, 1));
        row0_max = fmaxf(row0_max, __shfl_xor_sync(0xffffffff, row0_max, 2));
        row1_max = fmaxf(row1_max, __shfl_xor_sync(0xffffffff, row1_max, 1));
        row1_max = fmaxf(row1_max, __shfl_xor_sync(0xffffffff, row1_max, 2));

        const float m0_new = fmaxf(m0, row0_max);
        const float m1_new = fmaxf(m1, row1_max);
        const float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_o[dt][0] *= alpha0;
            acc_o[dt][1] *= alpha0;
            acc_o[dt][2] *= alpha1;
            acc_o[dt][3] *= alpha1;
        }

        float row0_sum = 0.0f;
        float row1_sum = 0.0f;
        uint32_t p_frag[2][4];

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int nt0 = kt * 2;
            const int nt1 = nt0 + 1;

            const float p00 = (acc_s[nt0][0] > -1e29f) ? exp2f(acc_s[nt0][0] - m0_new) : 0.0f;
            const float p01 = (acc_s[nt0][1] > -1e29f) ? exp2f(acc_s[nt0][1] - m0_new) : 0.0f;
            const float p10 = (acc_s[nt0][2] > -1e29f) ? exp2f(acc_s[nt0][2] - m1_new) : 0.0f;
            const float p11 = (acc_s[nt0][3] > -1e29f) ? exp2f(acc_s[nt0][3] - m1_new) : 0.0f;

            const float p02 = (acc_s[nt1][0] > -1e29f) ? exp2f(acc_s[nt1][0] - m0_new) : 0.0f;
            const float p03 = (acc_s[nt1][1] > -1e29f) ? exp2f(acc_s[nt1][1] - m0_new) : 0.0f;
            const float p12 = (acc_s[nt1][2] > -1e29f) ? exp2f(acc_s[nt1][2] - m1_new) : 0.0f;
            const float p13 = (acc_s[nt1][3] > -1e29f) ? exp2f(acc_s[nt1][3] - m1_new) : 0.0f;

            row0_sum += (p00 + p01) + (p02 + p03);
            row1_sum += (p10 + p11) + (p12 + p13);

            p_frag[kt][0] = pack_bf16_pair(p00, p01);
            p_frag[kt][1] = pack_bf16_pair(p10, p11);
            p_frag[kt][2] = pack_bf16_pair(p02, p03);
            p_frag[kt][3] = pack_bf16_pair(p12, p13);
        }

        row0_sum += __shfl_xor_sync(0xffffffff, row0_sum, 1);
        row0_sum += __shfl_xor_sync(0xffffffff, row0_sum, 2);
        row1_sum += __shfl_xor_sync(0xffffffff, row1_sum, 1);
        row1_sum += __shfl_xor_sync(0xffffffff, row1_sum, 2);

        l0 = l0 * alpha0 + row0_sum;
        l1 = l1 * alpha1 + row1_sum;
        m0 = m0_new;
        m1 = m1_new;

        // 3. O[16, 128] += P[16, 32] @ V[32, 128] via mma.sync.m16n8k16
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int r0 = kt * 16 + tid_in_group * 2;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d_col = dt * 8 + group_id;
                __nv_bfloat162 vb0 = make_bfloat162(sV[r0][d_col], sV[r0 + 1][d_col]);
                __nv_bfloat162 vb1 = make_bfloat162(sV[r1][d_col], sV[r1 + 1][d_col]);
                uint32_t b0, b1;
                memcpy(&b0, &vb0, sizeof(b0));
                memcpy(&b1, &vb1, sizeof(b1));
                mma_m16n8k16_bf16(
                    acc_o[dt][0], acc_o[dt][1], acc_o[dt][2], acc_o[dt][3],
                    p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                    b0, b1,
                    acc_o[dt][0], acc_o[dt][1], acc_o[dt][2], acc_o[dt][3]
                );
            }
        }
        __syncthreads();
    }

    // 4. Normalize and write O[16, 128] directly to attn_out_buf.
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (q_row0 < q_len) {
        __nv_bfloat16* o0 = o_ptr + (size_t)(q_tok_off + q_row0) * q_stride_tok + (size_t)qh * HD;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = dt * 8 + tid_in_group * 2;
            *reinterpret_cast<uint32_t*>(o0 + d) = pack_bf16_pair(acc_o[dt][0] * inv_l0, acc_o[dt][1] * inv_l0);
        }
    }
    if (q_row1 < q_len) {
        __nv_bfloat16* o1 = o_ptr + (size_t)(q_tok_off + q_row1) * q_stride_tok + (size_t)qh * HD;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = dt * 8 + tid_in_group * 2;
            *reinterpret_cast<uint32_t*>(o1 + d) = pack_bf16_pair(acc_o[dt][2] * inv_l1, acc_o[dt][3] * inv_l1);
        }
    }
}

// ============================================================================
// 2. GQA-Grouped Shared-KV Decode Attention (HeadDim = 128)
// ============================================================================
// Each block handles (req = blockIdx.x, kv_head = blockIdx.y) with `group_size` warps.
// All `group_size` Q heads share ONE coalesced 128-bit load of K and V into shared memory!
// Cuts KV cache global bandwidth by `group_size` (8x on Qwen3-32B)!
__global__ void flash_decode_gqa_bf16_hd128_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    __nv_bfloat16* __restrict__ o_ptr,
    int n_q_local,
    int n_kv_local,
    int max_seq_len,
    float scale
) {
    constexpr int HD = 128;
    constexpr int TILE_K = 16;
    __shared__ __nv_bfloat16 sK[TILE_K][HD];
    __shared__ __nv_bfloat16 sV[TILE_K][HD];

    const int req = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_threads = blockDim.x;
    const int group_size = n_q_local / n_kv_local;

    const int qh = kvh * group_size + warp_id;
    const int pos = (int)positions[req];
    const int kv_len = pos + 1;
    const int seq_id = (int)seq_ids[req];

    // Load Q[4 bf16] per lane (32 lanes * 4 = 128)
    const size_t q_off = (size_t)req * (size_t)(n_q_local * HD) + (size_t)qh * HD + lane * 4;
    const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr + q_off);
    __nv_bfloat162 q01, q23;
    memcpy(&q01, &q_raw.x, 4);
    memcpy(&q23, &q_raw.y, 4);
    const float2 qf01 = __bfloat1622float2(q01);
    const float2 qf23 = __bfloat1622float2(q23);
    const float scale_log2e = scale * LOG2E;
    const float q0 = qf01.x * scale_log2e;
    const float q1 = qf01.y * scale_log2e;
    const float q2 = qf23.x * scale_log2e;
    const float q3 = qf23.y * scale_log2e;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int kv_stride_tok = n_kv_local * HD;
    const size_t kv_seq_base = (size_t)seq_id * (size_t)max_seq_len * (size_t)kv_stride_tok + (size_t)kvh * HD;

    // Total int4 vectors in [TILE_K=16, HD=128] is 16 * 16 = 256.
    for (int kv_start = 0; kv_start < kv_len; kv_start += TILE_K) {
        const int tile_end = min(TILE_K, kv_len - kv_start);
        for (int vec_idx = tid; vec_idx < TILE_K * 16; vec_idx += n_threads) {
            const int r = vec_idx >> 4;
            const int c = (vec_idx & 15) << 3;
            if (r < tile_end) {
                const size_t off = kv_seq_base + (size_t)(kv_start + r) * kv_stride_tok + c;
                *reinterpret_cast<int4*>(&sK[r][c]) = __ldg(reinterpret_cast<const int4*>(k_cache + off));
                *reinterpret_cast<int4*>(&sV[r][c]) = __ldg(reinterpret_cast<const int4*>(v_cache + off));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < TILE_K; ++r) {
            if (r >= tile_end) break;
            const uint2 k_raw = *reinterpret_cast<const uint2*>(&sK[r][lane * 4]);
            __nv_bfloat162 k01, k23;
            memcpy(&k01, &k_raw.x, 4);
            memcpy(&k23, &k_raw.y, 4);
            const float2 kf01 = __bfloat1622float2(k01);
            const float2 kf23 = __bfloat1622float2(k23);

            float dot = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, off);
            }

            const float m_new = fmaxf(m_max, dot);
            const float alpha = (m_max > -1e29f) ? exp2f(m_max - m_new) : 0.0f;
            const float p = exp2f(dot - m_new);

            const uint2 v_raw = *reinterpret_cast<const uint2*>(&sV[r][lane * 4]);
            __nv_bfloat162 v01, v23;
            memcpy(&v01, &v_raw.x, 4);
            memcpy(&v23, &v_raw.y, 4);
            const float2 vf01 = __bfloat1622float2(v01);
            const float2 vf23 = __bfloat1622float2(v23);

            o0 = o0 * alpha + p * vf01.x;
            o1 = o1 * alpha + p * vf01.y;
            o2 = o2 * alpha + p * vf23.x;
            o3 = o3 * alpha + p * vf23.y;
            l_sum = l_sum * alpha + p;
            m_max = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2 out_raw;
    out_raw.x = pack_bf16_pair(o0 * inv_l, o1 * inv_l);
    out_raw.y = pack_bf16_pair(o2 * inv_l, o3 * inv_l);
    *reinterpret_cast<uint2*>(o_ptr + q_off) = out_raw;
}

// ============================================================================
// 3. Multi-Row 128-bit Vectorized BF16 GEMV for m = 1 (4 rows/warp, 16 rows/block)
// ============================================================================
// y[n] = W[n, k] @ x[k]   (k must be multiple of 256)
__global__ void __launch_bounds__(128, 4)
bf16_gemv_m1_4row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp_id) * 4;
    if (row_base >= n) return;

    const int k_vec = k >> 3; // int4 = 8 bf16
    const int4* __restrict__ x4 = reinterpret_cast<const int4*>(x);
    const int4* __restrict__ w4 = reinterpret_cast<const int4*>(w);

    const bool v0 = (row_base + 0) < n;
    const bool v1 = (row_base + 1) < n;
    const bool v2 = (row_base + 2) < n;
    const bool v3 = (row_base + 3) < n;

    const int4* __restrict__ w_r0 = w4 + (size_t)(row_base + 0) * k_vec;
    const int4* __restrict__ w_r1 = w4 + (size_t)(v1 ? (row_base + 1) : row_base) * k_vec;
    const int4* __restrict__ w_r2 = w4 + (size_t)(v2 ? (row_base + 2) : row_base) * k_vec;
    const int4* __restrict__ w_r3 = w4 + (size_t)(v3 ? (row_base + 3) : row_base) * k_vec;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto dot_int4 = [](const int4& a, const int4& b) -> float {
        __nv_bfloat162 a0, a1, a2, a3, b0, b1, b2, b3;
        memcpy(&a0, &a.x, 4); memcpy(&a1, &a.y, 4); memcpy(&a2, &a.z, 4); memcpy(&a3, &a.w, 4);
        memcpy(&b0, &b.x, 4); memcpy(&b1, &b.y, 4); memcpy(&b2, &b.z, 4); memcpy(&b3, &b.w, 4);
        float2 fa0 = __bfloat1622float2(a0), fb0 = __bfloat1622float2(b0);
        float2 fa1 = __bfloat1622float2(a1), fb1 = __bfloat1622float2(b1);
        float2 fa2 = __bfloat1622float2(a2), fb2 = __bfloat1622float2(b2);
        float2 fa3 = __bfloat1622float2(a3), fb3 = __bfloat1622float2(b3);
        return (fa0.x * fb0.x + fa0.y * fb0.y) + (fa1.x * fb1.x + fa1.y * fb1.y)
             + (fa2.x * fb2.x + fa2.y * fb2.y) + (fa3.x * fb3.x + fa3.y * fb3.y);
    };

    for (int i = lane; i < k_vec; i += 32) {
        const int4 xv = __ldg(x4 + i);
        const int4 wv0 = __ldg(w_r0 + i);
        const int4 wv1 = __ldg(w_r1 + i);
        const int4 wv2 = __ldg(w_r2 + i);
        const int4 wv3 = __ldg(w_r3 + i);
        acc0 += dot_int4(xv, wv0);
        acc1 += dot_int4(xv, wv1);
        acc2 += dot_int4(xv, wv2);
        acc3 += dot_int4(xv, wv3);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
        acc2 += __shfl_down_sync(0xffffffff, acc2, off);
        acc3 += __shfl_down_sync(0xffffffff, acc3, off);
    }

    if (lane == 0) {
        if (v0) y[row_base + 0] = __float2bfloat16(acc0);
        if (v1) y[row_base + 1] = __float2bfloat16(acc1);
        if (v2) y[row_base + 2] = __float2bfloat16(acc2);
        if (v3) y[row_base + 3] = __float2bfloat16(acc3);
    }
}

// ============================================================================
// 4. Multi-Batch 128-bit Vectorized BF16 GEMV for m = 2..8 (reads W ONCE for all m!)
// ============================================================================
template<int M>
__global__ void __launch_bounds__(128, 4)
bf16_gemv_small_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n) return;

    const int k_vec = k >> 3;
    const int4* __restrict__ x4 = reinterpret_cast<const int4*>(x);
    const int4* __restrict__ w_row = reinterpret_cast<const int4*>(w) + (size_t)row * k_vec;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const int4 wv = __ldg(w_row + i);
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &wv.x, 4); memcpy(&b1, &wv.y, 4); memcpy(&b2, &wv.z, 4); memcpy(&b3, &wv.w, 4);
        const float2 fb0 = __bfloat1622float2(b0);
        const float2 fb1 = __bfloat1622float2(b1);
        const float2 fb2 = __bfloat1622float2(b2);
        const float2 fb3 = __bfloat1622float2(b3);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int4 xv = __ldg(x4 + (size_t)m * k_vec + i);
            __nv_bfloat162 a0, a1, a2, a3;
            memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
            const float2 fa0 = __bfloat1622float2(a0);
            const float2 fa1 = __bfloat1622float2(a1);
            const float2 fa2 = __bfloat1622float2(a2);
            const float2 fa3 = __bfloat1622float2(a3);
            acc[m] += (fa0.x * fb0.x + fa0.y * fb0.y) + (fa1.x * fb1.x + fa1.y * fb1.y)
                    + (fa2.x * fb2.x + fa2.y * fb2.y) + (fa3.x * fb3.x + fa3.y * fb3.y);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
        }
        if (lane == 0) {
            y[(size_t)m * n + row] = __float2bfloat16(acc[m]);
        }
    }
}

// ============================================================================
// 5. 128-bit Vectorized P2P NVLink Add2 + Residual + RMSNorm
// ============================================================================
template<bool Reduced> __global__ void p2p_add2_rmsnorm_vec8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ local_delta,
    const __nv_bfloat16* __restrict__ peer_delta,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int m,
    int h,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;
    const int h_vec = h >> 3; // 8 bf16 per int4

    int4* __restrict__ h_row = reinterpret_cast<int4*>(hidden) + (size_t)row * h_vec;
    const int4* __restrict__ l_row = reinterpret_cast<const int4*>(local_delta) + (size_t)row * h_vec;
    const int4* __restrict__ p_row = Reduced ? nullptr : reinterpret_cast<const int4*>(peer_delta) + (size_t)row * h_vec;
    const int4* __restrict__ w_row = reinterpret_cast<const int4*>(weight);
    int4* __restrict__ o_row = reinterpret_cast<int4*>(out) + (size_t)row * h_vec;

    float sum_sq = 0.0f;
    for (int i = tid; i < h_vec; i += n_threads) {
        if constexpr(Reduced){
            const float2* sums=reinterpret_cast<const float2*>(local_delta)+(size_t)row*h/2+i*4;
            uint32_t nu[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                float2 v=sums[j];
                sum_sq+=v.x*v.x+v.y*v.y;
                nu[j]=pack_bf16_pair(v.x,v.y);
            }
            h_row[i]=make_int4(nu[0],nu[1],nu[2],nu[3]);
            continue;
        }
        int4 hv = h_row[i];
        int4 lv = l_row[i];
        int4 pv = p_row[i];

        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t lu[4] = {(uint32_t)lv.x, (uint32_t)lv.y, (uint32_t)lv.z, (uint32_t)lv.w};
        uint32_t pu[4] = {(uint32_t)pv.x, (uint32_t)pv.y, (uint32_t)pv.z, (uint32_t)pv.w};
        uint32_t nu[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, bl, bp;
            memcpy(&bh, &hu[j], 4); memcpy(&bl, &lu[j], 4); memcpy(&bp, &pu[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fl = __bfloat1622float2(bl);
            float2 fp = __bfloat1622float2(bp);
            float x0 = fh.x + fl.x + fp.x;
            float x1 = fh.y + fl.y + fp.y;
            sum_sq += x0 * x0 + x1 * x1;
            nu[j] = pack_bf16_pair(x0, x1);
        }
        h_row[i] = make_int4((int)nu[0], (int)nu[1], (int)nu[2], (int)nu[3]);
    }

    // Block reduction for sum_sq
    __shared__ float smem[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (n_threads >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int i = tid; i < h_vec; i += n_threads) {
        int4 hv = h_row[i];
        int4 wv = __ldg(w_row + i);
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t wu[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
        uint32_t ou[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, bw;
            memcpy(&bh, &hu[j], 4); memcpy(&bw, &wu[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fw = __bfloat1622float2(bw);
            ou[j] = pack_bf16_pair(fh.x * inv_rms * fw.x, fh.y * inv_rms * fw.y);
        }
        o_row[i] = make_int4((int)ou[0], (int)ou[1], (int)ou[2], (int)ou[3]);
    }
}

// ============================================================================
// 6. 2-GPU System-Scope P2P Barrier + 128-bit Vectorized Pair Sum (for TP4)
// ============================================================================
__global__ void p2p_barrier_2gpu_kernel(
    uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ peer_flag
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t next_val = local_flag[1] + 1u;
        local_flag[1] = next_val;
        // Release store to peer's arrival flag over NVLink/PCIe
        __threadfence_system();
        atomicExch_system(peer_flag, next_val);
        // Acquire spin on our own arrival flag
        while (atomicAdd_system(local_flag, 0u) < next_val) {
            // spin
        }
        __threadfence_system();
    }
}

__global__ void p2p_pair_sum_vec8_kernel(
    const __nv_bfloat16* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ peer_in,
    __nv_bfloat16* __restrict__ out,
    int n_elems
) {
    const int n_vec = n_elems >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;

    const int4 lv = reinterpret_cast<const int4*>(local_in)[idx];
    const int4 pv = reinterpret_cast<const int4*>(peer_in)[idx];

    uint32_t lu[4] = {(uint32_t)lv.x, (uint32_t)lv.y, (uint32_t)lv.z, (uint32_t)lv.w};
    uint32_t pu[4] = {(uint32_t)pv.x, (uint32_t)pv.y, (uint32_t)pv.z, (uint32_t)pv.w};
    uint32_t ou[4];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 bl, bp;
        memcpy(&bl, &lu[j], 4);
        memcpy(&bp, &pu[j], 4);
        float2 fl = __bfloat1622float2(bl);
        float2 fp = __bfloat1622float2(bp);
        ou[j] = pack_bf16_pair(fl.x + fp.x, fl.y + fp.y);
    }
    reinterpret_cast<int4*>(out)[idx] = make_int4((int)ou[0], (int)ou[1], (int)ou[2], (int)ou[3]);
}

// ============================================================================
// C FFI Entrypoints
// ============================================================================
extern "C" {

int chug_p2p_barrier_2gpu(
    void* stream_ptr,
    void* local_flag,
    void* peer_flag
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    p2p_barrier_2gpu_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint32_t*>(local_flag),
        reinterpret_cast<uint32_t*>(peer_flag)
    );
    return (int)cudaGetLastError();
}

int chug_p2p_pair_sum_vec8(
    void* stream_ptr,
    const void* local_in,
    const void* peer_in,
    void* out,
    int n_elems
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int n_vec = n_elems >> 3;
    int threads = 256;
    int blocks = (n_vec + threads - 1) / threads;
    p2p_pair_sum_vec8_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_in),
        reinterpret_cast<const __nv_bfloat16*>(peer_in),
        reinterpret_cast<__nv_bfloat16*>(out),
        n_elems
    );
    return (int)cudaGetLastError();
}

int chug_flash_attn_prefill_bf16_hd128(
    void* stream_ptr,
    const void* q_ptr,
    const void* k_cache,
    const void* v_cache,
    void* o_ptr,
    int q_tok_off,
    int q_pos0,
    int q_len,
    int kv_len,
    int seq_id,
    int n_q_local,
    int n_kv_local,
    int max_seq_len,
    float scale
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid((q_len + 63) / 64, n_q_local, 1);
    dim3 block(128, 1, 1);
    flash_attn_prefill_bf16_hd128_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_ptr),
        reinterpret_cast<const __nv_bfloat16*>(k_cache),
        reinterpret_cast<const __nv_bfloat16*>(v_cache),
        reinterpret_cast<__nv_bfloat16*>(o_ptr),
        q_tok_off, q_pos0, q_len, kv_len, seq_id,
        n_q_local, n_kv_local, max_seq_len, scale, SingleSpan{}
    );
    return (int)cudaGetLastError();
}

int chug_packed_prefill(
    void* stream_ptr, const void* q, const void* k, const void* v, void* o,
    const PrefillSpan* spans, int count, int heads, int kv_heads, int max_len, float scale
) {
    const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    for (int base = 0; base < count; base += 32) {
        PrefillBatch batch{};
        const int n = min(count - base, 32);
        int longest = 0;
        for (int i = 0; i < n; ++i) {
            batch.spans[i] = spans[base+i];
            longest = max(longest, spans[base+i].length);
        }
        dim3 grid((longest + 63) / 64, heads, n);
        flash_attn_prefill_bf16_hd128_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(o),
            0, 0, 0, 0, 0, heads, kv_heads, max_len, scale, batch);
        auto rc = cudaGetLastError();
        if (rc != cudaSuccess) return (int)rc;
    }
    return 0;
}

int chug_flash_decode_gqa_bf16_hd128(
    void* stream_ptr,
    const void* q_ptr,
    const void* k_cache,
    const void* v_cache,
    const uint32_t* positions,
    const uint32_t* seq_ids,
    void* o_ptr,
    int m,
    int n_q_local,
    int n_kv_local,
    int max_seq_len,
    float scale
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int group_size = n_q_local / n_kv_local;
    dim3 grid(m, n_kv_local, 1);
    dim3 block(group_size * 32, 1, 1);
    flash_decode_gqa_bf16_hd128_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_ptr),
        reinterpret_cast<const __nv_bfloat16*>(k_cache),
        reinterpret_cast<const __nv_bfloat16*>(v_cache),
        positions, seq_ids,
        reinterpret_cast<__nv_bfloat16*>(o_ptr),
        n_q_local, n_kv_local, max_seq_len, scale
    );
    return (int)cudaGetLastError();
}

int chug_bf16_gemv_small_m(
    void* stream_ptr,
    const void* x,
    const void* w,
    void* y,
    int m,
    int n,
    int k
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (m == 1) {
        dim3 grid((n + 15) / 16, 1, 1);
        dim3 block(128, 1, 1);
        bf16_gemv_m1_4row_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(w),
            reinterpret_cast<__nv_bfloat16*>(y),
            n, k
        );
        return (int)cudaGetLastError();
    }
    dim3 grid((n + 3) / 4, 1, 1);
    dim3 block(128, 1, 1);
    auto xp = reinterpret_cast<const __nv_bfloat16*>(x);
    auto wp = reinterpret_cast<const __nv_bfloat16*>(w);
    auto yp = reinterpret_cast<__nv_bfloat16*>(y);
    switch (m) {
        case 2: bf16_gemv_small_m_kernel<2><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        case 3: bf16_gemv_small_m_kernel<3><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        case 4: bf16_gemv_small_m_kernel<4><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        case 5: bf16_gemv_small_m_kernel<5><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        case 6: bf16_gemv_small_m_kernel<6><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        case 7: bf16_gemv_small_m_kernel<7><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        case 8: bf16_gemv_small_m_kernel<8><<<grid, block, 0, stream>>>(xp, wp, yp, n, k); break;
        default: return -1;
    }
    return (int)cudaGetLastError();
}

int chug_p2p_add2_rmsnorm_vec8(
    void* stream_ptr,
    void* hidden,
    const void* local_delta,
    const void* peer_delta,
    const void* weight,
    void* out,
    int m,
    int h,
    float eps
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (h >= 2048) ? 512 : 256;
    dim3 grid(m, 1, 1);
    dim3 block(threads, 1, 1);
    if(peer_delta) p2p_add2_rmsnorm_vec8_kernel<false><<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden),
        reinterpret_cast<const __nv_bfloat16*>(local_delta),
        reinterpret_cast<const __nv_bfloat16*>(peer_delta),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out),
        m, h, eps
    );
    else p2p_add2_rmsnorm_vec8_kernel<true><<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden),
        reinterpret_cast<const __nv_bfloat16*>(local_delta),
        reinterpret_cast<const __nv_bfloat16*>(peer_delta),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out),
        m, h, eps
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// ============================================================================
// 7. Sliced-Column Fused Residual Add + RMSNorm (for N-Split Overlapped TP4)
// ============================================================================
// `sliced_delta` holds `num_slices` contiguous `[m_stride, h / num_slices]` buffers back-to-back.
__global__ void sliced_add_rmsnorm_vec8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ sliced_delta,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int m,
    int m_stride,
    int h,
    int h_slice,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;
    const int h_vec = h >> 3;
    const int hs_vec = h_slice >> 3;

    int4* __restrict__ h_row = reinterpret_cast<int4*>(hidden) + (size_t)row * h_vec;
    const int4* __restrict__ d_base = reinterpret_cast<const int4*>(sliced_delta);
    const int4* __restrict__ w_row = reinterpret_cast<const int4*>(weight);
    int4* __restrict__ o_row = reinterpret_cast<int4*>(out) + (size_t)row * h_vec;

    float sum_sq = 0.0f;
    for (int i = tid; i < h_vec; i += n_threads) {
        const int s = i / hs_vec;
        const int c_vec = i - s * hs_vec;
        const size_t d_idx = ((size_t)s * m_stride + row) * hs_vec + c_vec;

        const int4 hv = h_row[i];
        const int4 dv = d_base[d_idx];
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t du[4] = {(uint32_t)dv.x, (uint32_t)dv.y, (uint32_t)dv.z, (uint32_t)dv.w};
        uint32_t nu[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, bd;
            memcpy(&bh, &hu[j], 4);
            memcpy(&bd, &du[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fd = __bfloat1622float2(bd);
            float x0 = fh.x + fd.x;
            float x1 = fh.y + fd.y;
            sum_sq += x0 * x0 + x1 * x1;
            nu[j] = pack_bf16_pair(x0, x1);
        }
        h_row[i] = make_int4((int)nu[0], (int)nu[1], (int)nu[2], (int)nu[3]);
    }

    __shared__ float smem[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (n_threads >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int i = tid; i < h_vec; i += n_threads) {
        const int4 hv = h_row[i];
        const int4 wv = __ldg(w_row + i);
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t wu[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
        uint32_t ou[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, bw;
            memcpy(&bh, &hu[j], 4);
            memcpy(&bw, &wu[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fw = __bfloat1622float2(bw);
            ou[j] = pack_bf16_pair(fh.x * inv_rms * fw.x, fh.y * inv_rms * fw.y);
        }
        o_row[i] = make_int4((int)ou[0], (int)ou[1], (int)ou[2], (int)ou[3]);
    }
}

__global__ void sliced_add_inplace_vec8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ sliced_delta,
    int m,
    int m_stride,
    int h,
    int h_slice
) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;
    const int h_vec = h >> 3;
    const int hs_vec = h_slice >> 3;

    int4* __restrict__ h_row = reinterpret_cast<int4*>(hidden) + (size_t)row * h_vec;
    const int4* __restrict__ d_base = reinterpret_cast<const int4*>(sliced_delta);

    for (int i = tid; i < h_vec; i += n_threads) {
        const int s = i / hs_vec;
        const int c_vec = i - s * hs_vec;
        const size_t d_idx = ((size_t)s * m_stride + row) * hs_vec + c_vec;

        const int4 hv = h_row[i];
        const int4 dv = d_base[d_idx];
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t du[4] = {(uint32_t)dv.x, (uint32_t)dv.y, (uint32_t)dv.z, (uint32_t)dv.w};
        uint32_t nu[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, bd;
            memcpy(&bh, &hu[j], 4);
            memcpy(&bd, &du[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fd = __bfloat1622float2(bd);
            nu[j] = pack_bf16_pair(fh.x + fd.x, fh.y + fd.y);
        }
        h_row[i] = make_int4((int)nu[0], (int)nu[1], (int)nu[2], (int)nu[3]);
    }
}

extern "C" {

int chug_sliced_add_rmsnorm_vec8(
    void* stream_ptr,
    void* hidden,
    const void* sliced_delta,
    const void* weight,
    void* out,
    int m,
    int m_stride,
    int h,
    int h_slice,
    float eps
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (h >= 2048) ? 512 : 256;
    dim3 grid(m, 1, 1);
    dim3 block(threads, 1, 1);
    sliced_add_rmsnorm_vec8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden),
        reinterpret_cast<const __nv_bfloat16*>(sliced_delta),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out),
        m, m_stride, h, h_slice, eps
    );
    return (int)cudaGetLastError();
}

int chug_sliced_add_inplace_vec8(
    void* stream_ptr,
    void* hidden,
    const void* sliced_delta,
    int m,
    int m_stride,
    int h,
    int h_slice
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (h >= 2048) ? 512 : 256;
    dim3 grid(m, 1, 1);
    dim3 block(threads, 1, 1);
    sliced_add_inplace_vec8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden),
        reinterpret_cast<const __nv_bfloat16*>(sliced_delta),
        m, m_stride, h, h_slice
    );
    return (int)cudaGetLastError();
}

} // extern "C"

__global__ void sliced_add2_rmsnorm_vec8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ sliced_a,
    const __nv_bfloat16* __restrict__ sliced_b,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int m,
    int m_stride,
    int h,
    int h_slice,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;
    const int h_vec = h >> 3;
    const int hs_vec = h_slice >> 3;

    int4* __restrict__ h_row = reinterpret_cast<int4*>(hidden) + (size_t)row * h_vec;
    const int4* __restrict__ a_base = reinterpret_cast<const int4*>(sliced_a);
    const int4* __restrict__ b_base = reinterpret_cast<const int4*>(sliced_b);
    const int4* __restrict__ w_row = reinterpret_cast<const int4*>(weight);
    int4* __restrict__ o_row = reinterpret_cast<int4*>(out) + (size_t)row * h_vec;

    float sum_sq = 0.0f;
    for (int i = tid; i < h_vec; i += n_threads) {
        const int s = i / hs_vec;
        const int c_vec = i - s * hs_vec;
        const size_t d_idx = ((size_t)s * m_stride + row) * hs_vec + c_vec;

        const int4 hv = h_row[i];
        const int4 av = a_base[d_idx];
        const int4 bv = b_base[d_idx];
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t au[4] = {(uint32_t)av.x, (uint32_t)av.y, (uint32_t)av.z, (uint32_t)av.w};
        uint32_t bu[4] = {(uint32_t)bv.x, (uint32_t)bv.y, (uint32_t)bv.z, (uint32_t)bv.w};
        uint32_t nu[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, ba, bb;
            memcpy(&bh, &hu[j], 4);
            memcpy(&ba, &au[j], 4);
            memcpy(&bb, &bu[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fa = __bfloat1622float2(ba);
            float2 fb = __bfloat1622float2(bb);
            float x0 = fh.x + fa.x + fb.x;
            float x1 = fh.y + fa.y + fb.y;
            sum_sq += x0 * x0 + x1 * x1;
            nu[j] = pack_bf16_pair(x0, x1);
        }
        h_row[i] = make_int4((int)nu[0], (int)nu[1], (int)nu[2], (int)nu[3]);
    }

    __shared__ float smem[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (n_threads >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int i = tid; i < h_vec; i += n_threads) {
        const int4 hv = h_row[i];
        const int4 wv = __ldg(w_row + i);
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t wu[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
        uint32_t ou[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, bw;
            memcpy(&bh, &hu[j], 4);
            memcpy(&bw, &wu[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fw = __bfloat1622float2(bw);
            ou[j] = pack_bf16_pair(fh.x * inv_rms * fw.x, fh.y * inv_rms * fw.y);
        }
        o_row[i] = make_int4((int)ou[0], (int)ou[1], (int)ou[2], (int)ou[3]);
    }
}

__global__ void sliced_add2_inplace_vec8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ sliced_a,
    const __nv_bfloat16* __restrict__ sliced_b,
    int m,
    int m_stride,
    int h,
    int h_slice
) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;
    const int h_vec = h >> 3;
    const int hs_vec = h_slice >> 3;

    int4* __restrict__ h_row = reinterpret_cast<int4*>(hidden) + (size_t)row * h_vec;
    const int4* __restrict__ a_base = reinterpret_cast<const int4*>(sliced_a);
    const int4* __restrict__ b_base = reinterpret_cast<const int4*>(sliced_b);

    for (int i = tid; i < h_vec; i += n_threads) {
        const int s = i / hs_vec;
        const int c_vec = i - s * hs_vec;
        const size_t d_idx = ((size_t)s * m_stride + row) * hs_vec + c_vec;

        const int4 hv = h_row[i];
        const int4 av = a_base[d_idx];
        const int4 bv = b_base[d_idx];
        uint32_t hu[4] = {(uint32_t)hv.x, (uint32_t)hv.y, (uint32_t)hv.z, (uint32_t)hv.w};
        uint32_t au[4] = {(uint32_t)av.x, (uint32_t)av.y, (uint32_t)av.z, (uint32_t)av.w};
        uint32_t bu[4] = {(uint32_t)bv.x, (uint32_t)bv.y, (uint32_t)bv.z, (uint32_t)bv.w};
        uint32_t nu[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 bh, ba, bb;
            memcpy(&bh, &hu[j], 4);
            memcpy(&ba, &au[j], 4);
            memcpy(&bb, &bu[j], 4);
            float2 fh = __bfloat1622float2(bh);
            float2 fa = __bfloat1622float2(ba);
            float2 fb = __bfloat1622float2(bb);
            nu[j] = pack_bf16_pair(fh.x + fa.x + fb.x, fh.y + fa.y + fb.y);
        }
        h_row[i] = make_int4((int)nu[0], (int)nu[1], (int)nu[2], (int)nu[3]);
    }
}

extern "C" {

int chug_sliced_add2_rmsnorm_vec8(
    void* stream_ptr,
    void* hidden,
    const void* sliced_a,
    const void* sliced_b,
    const void* weight,
    void* out,
    int m,
    int m_stride,
    int h,
    int h_slice,
    float eps
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (h >= 2048) ? 512 : 256;
    dim3 grid(m, 1, 1);
    dim3 block(threads, 1, 1);
    sliced_add2_rmsnorm_vec8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden),
        reinterpret_cast<const __nv_bfloat16*>(sliced_a),
        reinterpret_cast<const __nv_bfloat16*>(sliced_b),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out),
        m, m_stride, h, h_slice, eps
    );
    return (int)cudaGetLastError();
}

int chug_sliced_add2_inplace_vec8(
    void* stream_ptr,
    void* hidden,
    const void* sliced_a,
    const void* sliced_b,
    int m,
    int m_stride,
    int h,
    int h_slice
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (h >= 2048) ? 512 : 256;
    dim3 grid(m, 1, 1);
    dim3 block(threads, 1, 1);
    sliced_add2_inplace_vec8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden),
        reinterpret_cast<const __nv_bfloat16*>(sliced_a),
        reinterpret_cast<const __nv_bfloat16*>(sliced_b),
        m, m_stride, h, h_slice
    );
    return (int)cudaGetLastError();
}

} // extern "C"
#include "boundary.cuh"
#include "tp4.cuh"
#include "decode.cuh"

// The peer owns the higher token ids. The same tie break as argmax_rows
// selects the lower id. The caller holds the peer scores until the next step.
__global__ void merge_vocab_kernel(float *scores, unsigned *ids, const float *peer_scores,
                                   const unsigned *peer_ids, unsigned count) {
    unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < count && peer_scores[i] > scores[i]) {
        scores[i] = peer_scores[i];
        ids[i] = peer_ids[i];
    }
}
extern "C" int chug_merge_vocab(cudaStream_t stream, float *scores, unsigned *ids,
                               const float *peer_scores, const unsigned *peer_ids, unsigned count) {
    if (!count) return cudaSuccess;
    merge_vocab_kernel<<<(count+127)/128,128,0,stream>>>(scores,ids,peer_scores,peer_ids,count);
    return cudaGetLastError();
}
