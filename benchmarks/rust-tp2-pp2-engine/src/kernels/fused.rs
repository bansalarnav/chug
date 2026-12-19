use cuda_device::cuda_module;

/// Workspace uses 132 FP32 values per partition (two statistics, padding
/// and one unnormalized output vector) in the idle BF16 gate/up scratch.
/// Aim for a few waves of independent 128-thread blocks. Very short rows
/// need no second reduction. The grid stays fixed during CUDA graph replay.
pub fn kv_chunks(rows: usize, heads: usize, max_len: usize, scratch_bf16: usize) -> usize {
    let work = rows.saturating_mul(heads).max(1);
    512usize.div_ceil(work)
        .min(32)
        .min(max_len.div_ceil(128))
        .min(scratch_bf16 / work / 264)
        .max(1)
}


#[cuda_module]
#[allow(clippy::too_many_arguments)]
pub mod gpu {
    use cuda_device::atomic::{AtomicOrdering, SystemAtomicU32};
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };

    use crate::dtype::{Bf16, FloatElem};

    #[inline(always)]
    fn unpack_bf16x4(w: u64) -> (f32, f32, f32, f32) {
        let b0 = f32::from_bits(((w & 0xFFFF) as u32) << 16);
        let b1 = f32::from_bits((((w >> 16) & 0xFFFF) as u32) << 16);
        let b2 = f32::from_bits((((w >> 32) & 0xFFFF) as u32) << 16);
        let b3 = f32::from_bits(((w >> 48) as u32) << 16);
        (b0, b1, b2, b3)
    }

    #[inline(always)]
    fn pack_bf16x4(a0: f32, a1: f32, a2: f32, a3: f32) -> u64 {
        let b0 = Bf16::from_f32(a0).to_bits() as u64;
        let b1 = Bf16::from_f32(a1).to_bits() as u64;
        let b2 = Bf16::from_f32(a2).to_bits() as u64;
        let b3 = Bf16::from_f32(a3).to_bits() as u64;
        b0 | (b1 << 16) | (b2 << 32) | (b3 << 48)
    }

    #[inline(always)]
    fn warp_reduce_sum(mut val: f32) -> f32 {
        val += warp::shuffle_xor_f32(val, 16);
        val += warp::shuffle_xor_f32(val, 8);
        val += warp::shuffle_xor_f32(val, 4);
        val += warp::shuffle_xor_f32(val, 2);
        val += warp::shuffle_xor_f32(val, 1);
        val
    }

    #[inline(always)]
    fn warp_reduce_max_idx(mut val: f32, mut idx: u32) -> (f32, u32) {
        for offset in [16u32, 8, 4, 2, 1] {
            let other_val = warp::shuffle_xor_f32(val, offset);
            let other_idx = warp::shuffle_xor_f32(f32::from_bits(idx), offset).to_bits();
            if other_val > val || (other_val == val && other_idx < idx) {
                val = other_val;
                idx = other_idx;
            }
        }
        (val, idx)
    }

    /// Fused residual add + RMSNorm:
    ///   residual[r, c] += delta[r, c]
    ///   out[r, c] = (residual[r, c] * inv_rms) * weight[c]
    ///
    /// Grid: (n_rows,), Block: (block_size,) where block_size <= 1024 (e.g. 256 or 512).
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            hidden_dim > 0,
            residual.len() >= n_rows * hidden_dim,
            delta.len() >= n_rows * hidden_dim,
            out.len() >= n_rows * hidden_dim,
            weight.len() >= hidden_dim,
        ),
    )]
    pub fn add_rmsnorm<T: FloatElem>(
        mut residual: DisjointSlice<T>,
        delta: &[T],
        weight: &[T],
        mut out: DisjointSlice<T>,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
        let row = thread::blockIdx_x();
        if row >= n_rows {
            return;
        }
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let row_base = (row as usize) * (hidden_dim as usize);

        let mut local_sum = 0.0f32;
        let mut c = tid;
        while c < hidden_dim {
            let idx = row_base + c as usize;
            let v = unsafe { (*residual.get_unchecked_mut(idx)).to_f32() } + delta[idx].to_f32();
            unsafe {
                *residual.get_unchecked_mut(idx) = T::from_f32(v);
            }
            local_sum += v * v;
            c += bdim;
        }

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        local_sum = warp_reduce_sum(local_sum);
        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_sum);
            }
        }
        thread::sync_threads();

        if warp::warp_id() == 0 {
            let mut global_sum = if warp::lane_id() < bdim.div_ceil(32) {
                unsafe { smem.add(warp::lane_id() as usize).read() }
            } else {
                0.0
            };
            global_sum = warp_reduce_sum(global_sum);
            if tid == 0 {
                let inv_rms = 1.0 / (global_sum / (hidden_dim as f32) + eps).sqrt();
                unsafe {
                    smem.write(inv_rms);
                }
            }
        }
        thread::sync_threads();

        let inv_rms = unsafe { smem.read() };

        c = tid;
        while c < hidden_dim {
            let idx = row_base + c as usize;
            unsafe {
                let r = (*residual.get_unchecked_mut(idx)).to_f32();
                *out.get_unchecked_mut(idx) =
                    T::from_f32((r * inv_rms) * weight[c as usize].to_f32());
            }
            c += bdim;
        }
    }

    /// Vocab-parallel (or full) embedding lookup:
    /// For each token `t`, if `vocab_start <= token_ids[t] < vocab_end`, copies row
    /// `embed[(id - vocab_start), :]` into `out[t, :]`, otherwise writes zero.
    ///
    /// Grid: (n_tokens,), Block: (256,)
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            hidden_dim > 0,
            token_ids.len() >= n_tokens,
            out.len() >= n_tokens * hidden_dim,
        ),
    )]
    pub fn embed_lookup<T: FloatElem>(
        token_ids: &[u32],
        embed_table: &[T],
        mut out: DisjointSlice<T>,
        n_tokens: u32,
        hidden_dim: u32,
        vocab_start: u32,
        vocab_end: u32,
    ) {
        let t = thread::blockIdx_x();
        if t >= n_tokens {
            return;
        }
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let tok = token_ids[t as usize];
        let out_base = (t as usize) * (hidden_dim as usize);

        if tok >= vocab_start && tok < vocab_end {
            let src_base = ((tok - vocab_start) as usize) * (hidden_dim as usize);
            let mut c = tid;
            while c < hidden_dim {
                unsafe {
                    *out.get_unchecked_mut(out_base + c as usize) =
                        embed_table[src_base + c as usize];
                }
                c += bdim;
            }
        } else {
            let zero = T::from_f32(0.0);
            let mut c = tid;
            while c < hidden_dim {
                unsafe {
                    *out.get_unchecked_mut(out_base + c as usize) = zero;
                }
                c += bdim;
            }
        }
    }

    /// Gather rows at `indices[0..n_out]` from `src[*, hidden_dim]` into `dst[n_out, hidden_dim]`.
    /// Used at the end of prefill to extract the last token of each prompt before `lm_head`.
    ///
    /// Grid: (n_out,), Block: (256,)
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            hidden_dim > 0,
            indices.len() >= n_out,
            dst.len() >= n_out * hidden_dim,
        ),
    )]
    pub fn gather_rows<T: FloatElem>(
        src: &[T],
        indices: &[u32],
        mut dst: DisjointSlice<T>,
        n_out: u32,
        hidden_dim: u32,
    ) {
        let r = thread::blockIdx_x();
        if r >= n_out {
            return;
        }
        let src_row = indices[r as usize] as usize;
        let src_base = src_row * (hidden_dim as usize);
        let dst_base = (r as usize) * (hidden_dim as usize);
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let mut c = tid;
        while c < hidden_dim {
            unsafe {
                *dst.get_unchecked_mut(dst_base + c as usize) = src[src_base + c as usize];
            }
            c += bdim;
        }
    }

    /// Fused QKV split + optional per-head QK-Norm + NeoX RoPE + KV-cache scatter.
    ///
    /// Input `qkv`: `[n_tokens, (n_q_heads + 2 * n_kv_heads) * head_dim]`
    /// Output `q_out`: `[n_tokens, n_q_heads * head_dim]`
    /// Output `k_cache`, `v_cache`: `[max_seqs, max_seq_len, n_kv_heads, head_dim]`
    ///
    /// Grid: (n_tokens, n_q_heads + n_kv_heads), Block: (head_dim, 1) where head_dim <= 256.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            head_dim > 0,
            head_dim <= 256,
            n_q_heads > 0,
            n_kv_heads > 0,
            positions.len() >= n_tokens,
            seq_ids.len() >= n_tokens,
            q_out.len() >= n_tokens * n_q_heads * head_dim,
        ),
    )]
    pub fn qk_norm_rope_kv_scatter<T: FloatElem>(
        qkv: &[T],
        q_norm_w: &[T],
        k_norm_w: &[T],
        positions: &[u32],
        seq_ids: &[u32],
        mut q_out: DisjointSlice<T, thread::Index2D<1>>,
        mut k_cache: DisjointSlice<T, thread::Index2D<1>>,
        mut v_cache: DisjointSlice<T, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        use_qk_norm: u32,
        eps: f32,
        rope_theta: f32,
    ) {
        let token = thread::blockIdx_x();
        let head = thread::blockIdx_y();
        let d = thread::threadIdx_x();
        if token >= n_tokens || head >= n_q_heads + n_kv_heads || d >= head_dim {
            return;
        }

        let hd = head_dim as usize;
        let half = hd / 2;
        let qkv_stride = ((n_q_heads + 2 * n_kv_heads) as usize) * hd;
        let tok_qkv_base = (token as usize) * qkv_stride;

        static mut HEAD_BUF: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut REDUCE_BUF: SharedArray<f32, 8> = SharedArray::UNINIT;
        let head_smem = (&raw mut HEAD_BUF).cast::<f32>();
        let red_smem = (&raw mut REDUCE_BUF).cast::<f32>();

        let is_q = head < n_q_heads;
        let val = if is_q {
            qkv[tok_qkv_base + (head as usize) * hd + (d as usize)].to_f32()
        } else {
            let kh = (head - n_q_heads) as usize;
            let k_offset = (n_q_heads as usize) * hd + kh * hd + (d as usize);
            qkv[tok_qkv_base + k_offset].to_f32()
        };

        let normed = if use_qk_norm != 0 {
            let sum_sq = warp_reduce_sum(val * val);
            let num_warps = head_dim.div_ceil(32);
            if warp::lane_id() == 0 {
                unsafe {
                    red_smem.add(warp::warp_id() as usize).write(sum_sq);
                }
            }
            thread::sync_threads();
            if warp::warp_id() == 0 {
                let mut total = if warp::lane_id() < num_warps {
                    unsafe { red_smem.add(warp::lane_id() as usize).read() }
                } else {
                    0.0
                };
                total = warp_reduce_sum(total);
                if d == 0 {
                    let inv_rms = 1.0 / (total / (head_dim as f32) + eps).sqrt();
                    unsafe {
                        red_smem.write(inv_rms);
                    }
                }
            }
            thread::sync_threads();
            let inv_rms = unsafe { red_smem.read() };
            let w = if is_q {
                q_norm_w[d as usize].to_f32()
            } else {
                k_norm_w[d as usize].to_f32()
            };
            (val * inv_rms) * w
        } else {
            val
        };

        unsafe {
            head_smem.add(d as usize).write(normed);
        }
        thread::sync_threads();

        // NeoX RoPE: pair (p, p + half) in fast FP32
        let pos = unsafe { *positions.get_unchecked(token as usize) } as f32;
        let pair = if (d as usize) < half {
            d as usize
        } else {
            (d as usize) - half
        };
        let exponent = -2.0f32 * (pair as f32) / (hd as f32);
        let inv_freq = rope_theta.powf(exponent);
        let (sin, cos) = (pos * inv_freq).sin_cos();

        let lo = unsafe { head_smem.add(pair).read() };
        let hi = unsafe { head_smem.add(pair + half).read() };
        let rotated = if (d as usize) < half {
            lo * cos - hi * sin
        } else {
            hi * cos + lo * sin
        };

        if is_q {
            let out_idx =
                ((token as usize) * (n_q_heads as usize) + (head as usize)) * hd + (d as usize);
            unsafe {
                *q_out.get_unchecked_mut(out_idx) = T::from_f32(rotated);
            }
        } else {
            let kh = (head - n_q_heads) as usize;
            let seq_id = seq_ids[token as usize] as usize;
            let pos_u = positions[token as usize] as usize;
            let kv_idx = ((seq_id * (max_seq_len as usize) + pos_u) * (n_kv_heads as usize) + kh)
                * hd
                + (d as usize);
            let v_offset = ((n_q_heads + n_kv_heads) as usize) * hd + kh * hd + (d as usize);
            let v_val = qkv[tok_qkv_base + v_offset];
            unsafe {
                *k_cache.get_unchecked_mut(kv_idx) = T::from_f32(rotated);
                *v_cache.get_unchecked_mut(kv_idx) = v_val;
            }
        }
    }

    /// Four NeoX heads per CTA, one per warp. The four column groups
    /// reproduce the original warp XOR sums and the second-level reduction
    /// (groups 0+2 and 1+3). Rotating both halves in registers eliminates
    /// the shared exchange and halves the number of trigonometric evaluations.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            n_q_heads > 0,
            n_kv_heads > 0,
            head_dim == 128,
            positions.len() >= n_tokens,
            seq_ids.len() >= n_tokens,
            qkv.len() >= n_tokens * (n_q_heads + 2*n_kv_heads) * head_dim,
            q_out.len() >= n_tokens * n_q_heads * head_dim,
        ),
    )]
    pub fn warp_qk_norm_rope(
        qkv: &[Bf16],
        q_norm_w: &[Bf16],
        k_norm_w: &[Bf16],
        positions: &[u32],
        seq_ids: &[u32],
        mut q_out: DisjointSlice<Bf16, thread::Index2D<1>>,
        mut k_cache: DisjointSlice<Bf16, thread::Index2D<1>>,
        mut v_cache: DisjointSlice<Bf16, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        use_qk_norm: u32,
        eps: f32,
        rope_theta: f32,
    ) {
        let token = thread::blockIdx_x();
        let head = thread::blockIdx_y()*4 + warp::warp_id();
        if token>=n_tokens || head>=n_q_heads+n_kv_heads || head_dim != 128 {return;}
        let x=warp::lane_id() as usize;
        let is_q=head<n_q_heads;
        let pos=unsafe{*positions.get_unchecked(token as usize)};
        let offset=((token as usize)*(n_q_heads+2*n_kv_heads) as usize + head as usize)*128+x;
        let val = |i:usize| unsafe { qkv.get_unchecked(offset+i).to_f32() };
        let (mut a,mut b,mut c,mut d)=(val(0),val(32),val(64),val(96));
        let rot = |col: usize| {
            let exponent=-2.0 * (col as f32) / 128.0;
            (pos as f32 * rope_theta.powf(exponent)).sin_cos()
        };
        let (s0,c0)=rot(x);
        let (s1,c1)=rot(x+32);
        if use_qk_norm!=0 {
            let g0=warp_reduce_sum(a*a);
            let g1=warp_reduce_sum(b*b);
            let g2=warp_reduce_sum(c*c);
            let g3=warp_reduce_sum(d*d);
            let sum=(g0+g2)+(g1+g3);
            let inv=1.0/(sum / 128.0 + eps).sqrt();
            let w = if is_q { q_norm_w } else { k_norm_w };
            a=(a*inv)*w[x].to_f32();
            b=(b*inv)*w[x+32].to_f32();
            c=(c*inv)*w[x+64].to_f32();
            d=(d*inv)*w[x+96].to_f32();
        }
        let t0=Bf16::from_f32(a*c0-c*s0);
        let t1=Bf16::from_f32(b*c1-d*s1);
        let t2=Bf16::from_f32(c*c0+a*s0);
        let t3=Bf16::from_f32(d*c1+b*s1);
        let dst=if is_q {
            let index=(token as usize*n_q_heads as usize+head as usize)*128+x;
            unsafe {q_out.as_mut_ptr().add(index)}
        }else{
            let seq=unsafe{*seq_ids.get_unchecked(token as usize)};
            let index=((seq as usize * max_seq_len as usize + pos as usize)*n_kv_heads as usize+
                (head-n_q_heads) as usize)*128+x;
            let value=offset+n_kv_heads as usize*128;
            unsafe {
                for i in 0..4 {
                    *v_cache.get_unchecked_mut(index+i*32)=*qkv.get_unchecked(value+i*32);
                }
                k_cache.as_mut_ptr().add(index)
            }
        };
        unsafe {
            dst.write(t0);
            dst.add(32).write(t1);
            dst.add(64).write(t2);
            dst.add(96).write(t3);
        }
    }

    /// Fast warp-per-Q-head, KV-head-grouped online-softmax GQA attention.
    /// Works identically for prefill (causal up to `positions[t]`) and batched decode.
    ///
    /// Specialized register-resident path for `head_dim == 128` (zero `.local` spills,
    /// zero bounds-check branches, zero shared memory, zero `sync_threads()`), with a
    /// general fallback for any other `head_dim <= 256`.
    ///
    /// Grid: (n_tokens, n_kv_heads), Block: (group_size * 32, 1)
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            n_kv_heads > 0,
            n_q_heads > 0,
            head_dim > 0,
            head_dim <= 256,
            positions.len() >= n_tokens,
            seq_ids.len() >= n_tokens,
            q.len() >= n_tokens * n_q_heads * head_dim,
            out.len() >= n_tokens * n_q_heads * head_dim,
        ),
    )]
    pub fn batched_gqa_attention<T: FloatElem>(
        q: &[T],
        k_cache: &[T],
        v_cache: &[T],
        positions: &[u32],
        seq_ids: &[u32],
        mut out: DisjointSlice<T, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        scale: f32,
    ) {
        let token = thread::blockIdx_x();
        let kv_head = thread::blockIdx_y();
        let group_size = n_q_heads / n_kv_heads;
        let warp_in_group = warp::warp_id();
        if token >= n_tokens || kv_head >= n_kv_heads || warp_in_group >= group_size {
            return;
        }
        let q_head = kv_head * group_size + warp_in_group;
        let lane = warp::lane_id() as usize;
        let hd = head_dim as usize;

        let q_base = ((token as usize) * (n_q_heads as usize) + (q_head as usize)) * hd;
        let seq_id = unsafe { *seq_ids.get_unchecked(token as usize) } as usize;
        let active_len = (unsafe { *positions.get_unchecked(token as usize) } as usize) + 1;
        let kv_stride = (n_kv_heads as usize) * hd;
        let seq_kv_base =
            seq_id * (max_seq_len as usize) * kv_stride + (kv_head as usize) * hd;

        if hd == 128 {
            // Vectorized 64-bit (4 BF16s per load) register-resident fast path with fast exp2.
            let scale_log2 = scale * core::f32::consts::LOG2_E;
            let lane_d = lane * 4;
            let (q0, q1, q2, q3) = if core::mem::size_of::<T>() == 2 {
                let qw = unsafe { *(q.as_ptr().add(q_base + lane_d) as *const u64) };
                let (v0, v1, v2, v3) = unpack_bf16x4(qw);
                (v0 * scale_log2, v1 * scale_log2, v2 * scale_log2, v3 * scale_log2)
            } else {
                (
                    unsafe { (*q.get_unchecked(q_base + lane_d)).to_f32() } * scale_log2,
                    unsafe { (*q.get_unchecked(q_base + lane_d + 1)).to_f32() } * scale_log2,
                    unsafe { (*q.get_unchecked(q_base + lane_d + 2)).to_f32() } * scale_log2,
                    unsafe { (*q.get_unchecked(q_base + lane_d + 3)).to_f32() } * scale_log2,
                )
            };

            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            let mut kv_off = seq_kv_base + lane_d;
            let mut s = 0usize;
            if core::mem::size_of::<T>() == 2 {
                // 2x unrolled KV loop to hide DRAM latency with dual 64-bit loads.
                while s + 1 < active_len {
                    let kw0 = unsafe { *(k_cache.as_ptr().add(kv_off) as *const u64) };
                    let kw1 = unsafe { *(k_cache.as_ptr().add(kv_off + kv_stride) as *const u64) };
                    let vw0 = unsafe { *(v_cache.as_ptr().add(kv_off) as *const u64) };
                    let vw1 = unsafe { *(v_cache.as_ptr().add(kv_off + kv_stride) as *const u64) };

                    let (k0, k1, k2, k3) = unpack_bf16x4(kw0);
                    let score0 = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
                    let (k4, k5, k6, k7) = unpack_bf16x4(kw1);
                    let score1 = warp_reduce_sum(q0 * k4 + q1 * k5 + q2 * k6 + q3 * k7);

                    let new_m = m.max(score0.max(score1));
                    let rescale = if l == 0.0 { 0.0 } else { (m - new_m).exp2() };
                    let w0 = (score0 - new_m).exp2();
                    let w1 = (score1 - new_m).exp2();
                    l = l * rescale + w0 + w1;

                    let (v0, v1, v2, v3) = unpack_bf16x4(vw0);
                    let (v4, v5, v6, v7) = unpack_bf16x4(vw1);
                    a0 = a0 * rescale + w0 * v0 + w1 * v4;
                    a1 = a1 * rescale + w0 * v1 + w1 * v5;
                    a2 = a2 * rescale + w0 * v2 + w1 * v6;
                    a3 = a3 * rescale + w0 * v3 + w1 * v7;
                    m = new_m;

                    kv_off += 2 * kv_stride;
                    s += 2;
                }
            }
            while s < active_len {
                let (k0, k1, k2, k3) = if core::mem::size_of::<T>() == 2 {
                    let kw = unsafe { *(k_cache.as_ptr().add(kv_off) as *const u64) };
                    unpack_bf16x4(kw)
                } else {
                    (
                        unsafe { (*k_cache.get_unchecked(kv_off)).to_f32() },
                        unsafe { (*k_cache.get_unchecked(kv_off + 1)).to_f32() },
                        unsafe { (*k_cache.get_unchecked(kv_off + 2)).to_f32() },
                        unsafe { (*k_cache.get_unchecked(kv_off + 3)).to_f32() },
                    )
                };

                let score = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);

                let new_m = m.max(score);
                let rescale = if l == 0.0 { 0.0 } else { (m - new_m).exp2() };
                let w = (score - new_m).exp2();
                l = l * rescale + w;

                let (v0, v1, v2, v3) = if core::mem::size_of::<T>() == 2 {
                    let vw = unsafe { *(v_cache.as_ptr().add(kv_off) as *const u64) };
                    unpack_bf16x4(vw)
                } else {
                    (
                        unsafe { (*v_cache.get_unchecked(kv_off)).to_f32() },
                        unsafe { (*v_cache.get_unchecked(kv_off + 1)).to_f32() },
                        unsafe { (*v_cache.get_unchecked(kv_off + 2)).to_f32() },
                        unsafe { (*v_cache.get_unchecked(kv_off + 3)).to_f32() },
                    )
                };

                a0 = a0 * rescale + w * v0;
                a1 = a1 * rescale + w * v1;
                a2 = a2 * rescale + w * v2;
                a3 = a3 * rescale + w * v3;
                m = new_m;

                kv_off += kv_stride;
                s += 1;
            }

            let inv_l = 1.0 / l;
            if core::mem::size_of::<T>() == 2 {
                let packed = pack_bf16x4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
                unsafe {
                    let dst_ptr = out.get_unchecked_mut(q_base + lane_d) as *mut T as *mut u64;
                    *dst_ptr = packed;
                }
            } else {
                unsafe {
                    *out.get_unchecked_mut(q_base + lane_d) = T::from_f32(a0 * inv_l);
                    *out.get_unchecked_mut(q_base + lane_d + 1) = T::from_f32(a1 * inv_l);
                    *out.get_unchecked_mut(q_base + lane_d + 2) = T::from_f32(a2 * inv_l);
                    *out.get_unchecked_mut(q_base + lane_d + 3) = T::from_f32(a3 * inv_l);
                }
            }
            return;
        }

        // General fallback for any other head_dim <= 256 (multiple of 32).
        let elems = hd / 32;
        let mut q_reg = [0.0f32; 8];
        for i in 0..elems {
            q_reg[i] = unsafe { (*q.get_unchecked(q_base + lane + i * 32)).to_f32() } * scale;
        }

        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut acc = [0.0f32; 8];

        for s in 0..active_len {
            let kv_base = seq_kv_base + s * kv_stride;
            let mut dot = 0.0f32;
            for i in 0..elems {
                dot += q_reg[i] * unsafe { (*k_cache.get_unchecked(kv_base + lane + i * 32)).to_f32() };
            }
            let score = warp_reduce_sum(dot);

            let new_m = m.max(score);
            let rescale = if l == 0.0 { 0.0 } else { (m - new_m).exp() };
            let w = (score - new_m).exp();
            l = l * rescale + w;
            for i in 0..elems {
                acc[i] = acc[i] * rescale
                    + w * unsafe { (*v_cache.get_unchecked(kv_base + lane + i * 32)).to_f32() };
            }
            m = new_m;
        }

        let inv_l = 1.0 / l;
        for i in 0..elems {
            unsafe {
                *out.get_unchecked_mut(q_base + lane + i * 32) = T::from_f32(acc[i] * inv_l);
            }
        }
    }

    /// Per-row argmax over `[n_rows, vocab_shard]`.
    /// Writes `out_vals[row]` (max f32 logit) and `out_ids[row]` (global token id = local_idx + vocab_offset).
    ///
    /// Grid: (n_rows,), Block: (256,)
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            vocab_shard > 0,
            logits.len() >= n_rows * vocab_shard,
            out_vals.len() >= n_rows,
            out_ids.len() >= n_rows,
        ),
    )]
    pub fn argmax_rows<T: FloatElem>(
        logits: &[T],
        mut out_vals: DisjointSlice<f32>,
        mut out_ids: DisjointSlice<u32>,
        n_rows: u32,
        vocab_shard: u32,
        vocab_offset: u32,
    ) {
        let row = thread::blockIdx_x();
        if row >= n_rows {
            return;
        }
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let base = (row as usize) * (vocab_shard as usize);

        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = u32::MAX;
        if core::mem::size_of::<T>() == 2 && (vocab_shard & 3) == 0 {
            let v4 = vocab_shard >> 2;
            let mut c4 = tid;
            while c4 < v4 {
                let col = c4 << 2;
                let w = unsafe { *(logits.as_ptr().add(base + col as usize) as *const u64) };
                let (v0, v1, v2, v3) = unpack_bf16x4(w);
                if v0 > best_val {
                    best_val = v0;
                    best_idx = col;
                }
                if v1 > best_val {
                    best_val = v1;
                    best_idx = col + 1;
                }
                if v2 > best_val {
                    best_val = v2;
                    best_idx = col + 2;
                }
                if v3 > best_val {
                    best_val = v3;
                    best_idx = col + 3;
                }
                c4 += bdim;
            }
        } else {
            let mut c = tid;
            while c < vocab_shard {
                let v = unsafe { (*logits.get_unchecked(base + c as usize)).to_f32() };
                if v > best_val {
                    best_val = v;
                    best_idx = c;
                }
                c += bdim;
            }
        }

        let (w_val, w_idx) = warp_reduce_max_idx(best_val, best_idx);

        static mut VAL_SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        static mut IDX_SMEM: SharedArray<u32, 32> = SharedArray::UNINIT;
        let v_smem = (&raw mut VAL_SMEM).cast::<f32>();
        let i_smem = (&raw mut IDX_SMEM).cast::<u32>();

        if warp::lane_id() == 0 {
            unsafe {
                v_smem.add(warp::warp_id() as usize).write(w_val);
                i_smem.add(warp::warp_id() as usize).write(w_idx);
            }
        }
        thread::sync_threads();

        if warp::warp_id() == 0 {
            let num_warps = bdim.div_ceil(32);
            let (mut fv, mut fi) = if warp::lane_id() < num_warps {
                unsafe {
                    (
                        v_smem.add(warp::lane_id() as usize).read(),
                        i_smem.add(warp::lane_id() as usize).read(),
                    )
                }
            } else {
                (f32::NEG_INFINITY, u32::MAX)
            };
            (fv, fi) = warp_reduce_max_idx(fv, fi);
            if tid == 0 {
                unsafe {
                    *out_vals.get_unchecked_mut(row as usize) = fv;
                    *out_ids.get_unchecked_mut(row as usize) = fi + vocab_offset;
                }
            }
        }
    }

    /// Bounded in-place vector addition for the first `n_elems` elements.
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (dst.len() >= n_elems, src.len() >= n_elems),
    )]
    pub fn add_inplace_n<T: FloatElem>(mut dst: DisjointSlice<T>, src: &[T], n_elems: u32) {
        let i = thread::index_1d().get();
        if i < n_elems as usize {
            unsafe {
                let d = (*dst.get_unchecked_mut(i)).to_f32() + src[i].to_f32();
                *dst.get_unchecked_mut(i) = T::from_f32(d);
            }
        }
    }

    /// Bounded RMSNorm for the first `n_rows` rows of `[*, hidden_dim]`.
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            hidden_dim > 0,
            x.len() >= n_rows * hidden_dim,
            out.len() >= n_rows * hidden_dim,
            weight.len() >= hidden_dim,
        ),
    )]
    pub fn rmsnorm_n<T: FloatElem>(
        x: &[T],
        weight: &[T],
        mut out: DisjointSlice<T>,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
        let row = thread::blockIdx_x();
        if row >= n_rows {
            return;
        }
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let row_base = (row as usize) * (hidden_dim as usize);

        let mut local_sum = 0.0f32;
        let mut c = tid;
        while c < hidden_dim {
            let v = x[row_base + c as usize].to_f32();
            local_sum += v * v;
            c += bdim;
        }

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        local_sum = warp_reduce_sum(local_sum);
        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_sum);
            }
        }
        thread::sync_threads();

        if warp::warp_id() == 0 {
            let mut global_sum = if warp::lane_id() < bdim.div_ceil(32) {
                unsafe { smem.add(warp::lane_id() as usize).read() }
            } else {
                0.0
            };
            global_sum = warp_reduce_sum(global_sum);
            if tid == 0 {
                let inv_rms = 1.0 / (global_sum / (hidden_dim as f32) + eps).sqrt();
                unsafe {
                    smem.write(inv_rms);
                }
            }
        }
        thread::sync_threads();

        let inv_rms = unsafe { smem.read() };

        c = tid;
        while c < hidden_dim {
            let idx = row_base + c as usize;
            unsafe {
                *out.get_unchecked_mut(idx) =
                    T::from_f32((x[idx].to_f32() * inv_rms) * weight[c as usize].to_f32());
            }
            c += bdim;
        }
    }

    /// Bounded SwiGLU for `n_tokens` rows of `[*, 2 * intermediate_dim]` -> `[*, intermediate_dim]`.
    /// Uses 64-bit (`u64`, 4x BF16) vectorized loads/stores when `intermediate_dim % 4 == 0`.
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            intermediate_dim > 0,
            gate_up.len() >= n_tokens * 2 * intermediate_dim,
            out.len() >= n_tokens * intermediate_dim,
        ),
    )]
    pub fn swiglu_n<T: FloatElem>(
        gate_up: &[T],
        mut out: DisjointSlice<T>,
        n_tokens: u32,
        intermediate_dim: u32,
    ) {
        let d = intermediate_dim as usize;
        if core::mem::size_of::<T>() == 2 && (d & 3) == 0 {
            let i4 = thread::index_1d().get();
            let d4 = d >> 2;
            let total4 = (n_tokens as usize) * d4;
            if i4 >= total4 {
                return;
            }
            let token = i4 / d4;
            let col = (i4 % d4) << 2;
            let row_base = token * (2 * d);
            unsafe {
                let gw = *(gate_up.as_ptr().add(row_base + col) as *const u64);
                let uw = *(gate_up.as_ptr().add(row_base + d + col) as *const u64);
                let (g0, g1, g2, g3) = unpack_bf16x4(gw);
                let (u0, u1, u2, u3) = unpack_bf16x4(uw);
                let o0 = (g0 / (1.0 + (-g0).exp())) * u0;
                let o1 = (g1 / (1.0 + (-g1).exp())) * u1;
                let o2 = (g2 / (1.0 + (-g2).exp())) * u2;
                let o3 = (g3 / (1.0 + (-g3).exp())) * u3;
                *(out.get_unchecked_mut(i4 << 2) as *mut T as *mut u64) =
                    pack_bf16x4(o0, o1, o2, o3);
            }
            return;
        }
        let i = thread::index_1d().get();
        let total = (n_tokens as usize) * d;
        if i >= total {
            return;
        }
        let token = i / d;
        let col = i % d;
        let row_base = token * (2 * d);
        let g = unsafe { (*gate_up.get_unchecked(row_base + col)).to_f32() };
        let u = unsafe { (*gate_up.get_unchecked(row_base + d + col)).to_f32() };
        let silu = g / (1.0 + (-g).exp());
        unsafe {
            *out.get_unchecked_mut(i) = T::from_f32(silu * u);
        }
    }

    /// 4-warp Split-KV GQA attention for small batches (e.g. m <= 16),
    /// launching `Grid(n_tokens, n_q_heads), Block(128, 1)` where 4 warps scan
    /// KV positions in parallel (stride 4) and merge in shared memory.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            n_kv_heads > 0,
            n_q_heads > 0,
            head_dim == 128,
            positions.len() >= n_tokens,
            seq_ids.len() >= n_tokens,
            q.len() >= n_tokens * n_q_heads * head_dim,
            out.len() >= n_tokens * n_q_heads * head_dim,
        ),
    )]
    pub fn batched_gqa_attention_small_m(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
        positions: &[u32],
        seq_ids: &[u32],
        out: DisjointSlice<Bf16, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        scale: f32,
    ) {
        small_gqa::<1>(q, k_cache, v_cache, positions, seq_ids, out, n_tokens,
            n_q_heads, n_kv_heads, head_dim, max_seq_len, scale, 0);
    }

    /// Fetch several independent cache lines ahead of the ordered softmax.
    /// Preserve the original mapping of positions to warps and FP32 merge.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            n_kv_heads > 0,
            n_q_heads > 0,
            head_dim == 128,
            positions.len() >= n_tokens,
            seq_ids.len() >= n_tokens,
            q.len() >= n_tokens * n_q_heads * head_dim,
            out.len() >= n_tokens * n_q_heads * head_dim,
        ),
    )]
    pub fn prefetch_gqa_attention(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
        positions: &[u32],
        seq_ids: &[u32],
        out: DisjointSlice<Bf16, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        scale: f32,
    ) {
        small_gqa::<8>(q, k_cache, v_cache, positions, seq_ids, out, n_tokens,
            n_q_heads, n_kv_heads, head_dim, max_seq_len, scale, 0);
    }

    /// Partition a long KV sequence across blocks of four warps. Each
    /// block writes a disjoint FP32 state for the following merge kernel.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            n_kv_heads > 0,
            n_q_heads > 0,
            head_dim == 128,
            positions.len() >= n_tokens,
            seq_ids.len() >= n_tokens,
            q.len() >= n_tokens * n_q_heads * head_dim,
            parts > 0,
            out.len() >= n_tokens * n_q_heads * parts * 264,
        ),
    )]
    pub fn partial_gqa_attention(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
        positions: &[u32],
        seq_ids: &[u32],
        out: DisjointSlice<Bf16, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        scale: f32,
        parts: u32,
    ) {
        small_gqa::<8>(q, k_cache, v_cache, positions, seq_ids, out, n_tokens,
            n_q_heads, n_kv_heads, head_dim, max_seq_len, scale, parts);
    }

    #[inline(always)]
    fn small_gqa<const N: usize>(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
        positions: &[u32],
        seq_ids: &[u32],
        mut out: DisjointSlice<Bf16, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        scale: f32,
        parts: u32,
    ) {
        let token = thread::blockIdx_x();
        let group = thread::blockIdx_y();
        let q_head = if parts == 0 { group } else { group / parts };
        if token >= n_tokens || q_head >= n_q_heads {
            return;
        }
        let group_size = n_q_heads / n_kv_heads;
        let kv_head = q_head / group_size;
        let warp_id = warp::warp_id() as usize;
        let lane = warp::lane_id() as usize;
        let lane_d = lane * 4;
        let hd = head_dim as usize;
        let scale_log2 = scale * core::f32::consts::LOG2_E;

        let q_base = ((token as usize) * (n_q_heads as usize) + (q_head as usize)) * hd;
        let qw = unsafe { *(q.as_ptr().add(q_base + lane_d) as *const u64) };
        let (qv0, qv1, qv2, qv3) = unpack_bf16x4(qw);
        let (q0, q1, q2, q3) = (
            qv0 * scale_log2,
            qv1 * scale_log2,
            qv2 * scale_log2,
            qv3 * scale_log2,
        );

        let seq_id = unsafe { *seq_ids.get_unchecked(token as usize) } as usize;
        let len = unsafe { *positions.get_unchecked(token as usize) } + 1;
        let (start, active_len) = if parts == 0 {
            (0, len as usize)
        } else {
            // One graph also serves ragged rows. Never consume a partial
            // that was left behind by a longer request in this KV slot.
            let active = parts.min((len+127)/128);
            let part = group % parts;
            if part >= active { return; }
            ((len*part/active) as usize, (len*(part+1)/active) as usize)
        };
        let kv_stride = (n_kv_heads as usize) * hd;
        let seq_kv_base =
            seq_id * (max_seq_len as usize) * kv_stride + (kv_head as usize) * hd + lane_d;

        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;

        let mut s = start + warp_id;
        let mut kv_off = seq_kv_base + s * kv_stride;
        let step_stride = 4 * kv_stride;
        while s < active_len {
            let mut keys = [0u64; 8];
            let mut values = [0u64; 8];
            // Turn independent cache loads into a group of outstanding reads.
            // Clamp tail addresses to the first valid position in this group.
            for j in 0..N {
                let off = if s + 4 * j < active_len { kv_off + j * step_stride } else { kv_off };
                unsafe {
                    keys[j] = *(k_cache.as_ptr().add(off) as *const u64);
                    values[j] = *(v_cache.as_ptr().add(off) as *const u64);
                }
            }
            // Constant indices keep the input tiles in registers. An
            // indexed inner loop causes the PTX backend to spill both arrays.
            let mut consume = |kw:u64, vw:u64| {
                let (k0, k1, k2, k3) = unpack_bf16x4(kw);
                let score = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);

                let new_m = m.max(score);
                let rescale = if l == 0.0 { 0.0 } else { (m - new_m).exp2() };
                let w = (score - new_m).exp2();
                l = l * rescale + w;

                let (v0, v1, v2, v3) = unpack_bf16x4(vw);
                a0 = a0 * rescale + w * v0;
                a1 = a1 * rescale + w * v1;
                a2 = a2 * rescale + w * v2;
                a3 = a3 * rescale + w * v3;
                m = new_m;
            };
            consume(keys[0],values[0]);
            if N == 8 {
                if s + 4 < active_len { consume(keys[1],values[1]); }
                if s + 8 < active_len { consume(keys[2],values[2]); }
                if s + 12 < active_len { consume(keys[3],values[3]); }
                if s + 16 < active_len { consume(keys[4],values[4]); }
                if s + 20 < active_len { consume(keys[5],values[5]); }
                if s + 24 < active_len { consume(keys[6],values[6]); }
                if s + 28 < active_len { consume(keys[7],values[7]); }
            }
            kv_off += N * step_stride;
            s += N * 4;
        }

        // Merge 4 warps in shared memory: M[4], L[4], A[4 * 128]
        static mut SM_M: SharedArray<f32, 4> = SharedArray::UNINIT;
        static mut SM_L: SharedArray<f32, 4> = SharedArray::UNINIT;
        static mut SM_A: SharedArray<f32, 512> = SharedArray::UNINIT;
        let sm_m = (&raw mut SM_M).cast::<f32>();
        let sm_l = (&raw mut SM_L).cast::<f32>();
        let sm_a = (&raw mut SM_A).cast::<f32>();

        if lane == 0 {
            unsafe {
                sm_m.add(warp_id).write(m);
                sm_l.add(warp_id).write(l);
            }
        }
        unsafe {
            let base = warp_id * 128 + lane_d;
            sm_a.add(base).write(a0);
            sm_a.add(base + 1).write(a1);
            sm_a.add(base + 2).write(a2);
            sm_a.add(base + 3).write(a3);
        }
        thread::sync_threads();

        if warp_id == 0 {
            let m0 = unsafe { sm_m.add(0).read() };
            let m1 = unsafe { sm_m.add(1).read() };
            let m2 = unsafe { sm_m.add(2).read() };
            let m3 = unsafe { sm_m.add(3).read() };
            let gm = m0.max(m1).max(m2.max(m3));

            let l0 = unsafe { sm_l.add(0).read() };
            let l1 = unsafe { sm_l.add(1).read() };
            let l2 = unsafe { sm_l.add(2).read() };
            let l3 = unsafe { sm_l.add(3).read() };

            let w0 = if l0 == 0.0 { 0.0 } else { (m0 - gm).exp2() };
            let w1 = if l1 == 0.0 { 0.0 } else { (m1 - gm).exp2() };
            let w2 = if l2 == 0.0 { 0.0 } else { (m2 - gm).exp2() };
            let w3 = if l3 == 0.0 { 0.0 } else { (m3 - gm).exp2() };
            let gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;

            let mut o0 = 0.0f32;
            let mut o1 = 0.0f32;
            let mut o2 = 0.0f32;
            let mut o3 = 0.0f32;
            let ws = [w0, w1, w2, w3];
            for k in 0..4usize {
                let wk = ws[k];
                if wk != 0.0 {
                    let base = k * 128 + lane_d;
                    unsafe {
                        o0 += wk * sm_a.add(base).read();
                        o1 += wk * sm_a.add(base + 1).read();
                        o2 += wk * sm_a.add(base + 2).read();
                        o3 += wk * sm_a.add(base + 3).read();
                    }
                }
            }

            if parts > 0 {
                let index = token as usize * n_q_heads as usize * parts as usize + group as usize;
                // The allocator supplies aligned storage. Each group owns
                // 264 BF16 slots, and each lane stores four distinct floats.
                unsafe {
                    let offset = index * 264;
                    if lane == 0 {
                        let meta = out.as_mut_ptr().add(offset) as *mut f32;
                        meta.write(gm);
                        meta.add(1).write(gl);
                    }
                    let ptr = out.as_mut_ptr().add(offset + 8 + 2*lane_d) as *mut f32;
                    ptr.write(o0);
                    ptr.add(1).write(o1);
                    ptr.add(2).write(o2);
                    ptr.add(3).write(o3);
                }
                return;
            }
            let inv_gl = 1.0 / gl;
            let packed = pack_bf16x4(o0 * inv_gl, o1 * inv_gl, o2 * inv_gl, o3 * inv_gl);
            unsafe {
                let dst_ptr = out.as_mut_ptr().add(q_base + lane_d) as *mut u64;
                *dst_ptr = packed;
            }
        }
    }

    /// Merge log-sum-exp statistics and unnormalized vectors in FP32.
    /// One warp per query head. Round to BF16 once, after normalization.
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            parts > 0,
            positions.len() >= n_tokens,
            scratch.len() >= n_tokens * n_q_heads * parts * 264,
            out.len() >= n_tokens * n_q_heads * 128,
        ),
    )]
    pub fn merge_gqa_attention(
        scratch: &[Bf16],
        positions: &[u32],
        mut out: DisjointSlice<Bf16, thread::Index2D<1>>,
        n_tokens: u32,
        n_q_heads: u32,
        parts: u32,
    ) {
        let token = thread::blockIdx_x();
        let head = thread::blockIdx_y();
        if token >= n_tokens || head >= n_q_heads { return; }
        let row = (token * n_q_heads + head) as usize;
        let col = 4 * warp::lane_id() as usize;
        let len = unsafe { *positions.get_unchecked(token as usize) } + 1;
        let active = parts.min((len+127)/128) as usize;
        let base = unsafe { (scratch.as_ptr() as *const f32).add(row * parts as usize * 132) };
        let mut high = f32::NEG_INFINITY;
        for part in 0..active {
            high = high.max(unsafe { *base.add(part*132) });
        }
        let mut norm = 0.0f32;
        let (mut a,mut b,mut c,mut d) = (0.0f32,0.0f32,0.0f32,0.0f32);
        for part in 0..active {
            unsafe {
                let v = base.add(part*132);
                let weight = (v.read() - high).exp2();
                norm += weight * v.add(1).read();
                let x = v.add(4+col);
                a += weight*x.read();
                b += weight*x.add(1).read();
                c += weight*x.add(2).read();
                d += weight*x.add(3).read();
            }
        }
        let inv = 1.0 / norm;
        let packed = pack_bf16x4(a*inv, b*inv, c*inv, d*inv);
        unsafe {
            let ptr = out.as_mut_ptr().add(row*128+col) as *mut u64;
            ptr.write(packed);
        }
    }

    /// Ultra-low-latency 2-GPU NVLink P2P release/acquire barrier with device-resident
    /// monotonic counter (`local_flag[0]` = peer-written arrival flag, `local_flag[1]` = local step counter).
    /// Zero changing kernel arguments -> 100% CUDA-Graph-capturable!
    /// Grid: (1,), Block: (1,)
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (local_flag.len() >= 2),
    )]
    pub fn p2p_barrier_2gpu(mut local_flag: DisjointSlice<u32>, peer_flag_ptr: u64) {
        if thread::blockIdx_x() == 0 && thread::threadIdx_x() == 0 {
            unsafe {
                let ctr = local_flag.get_unchecked_mut(1);
                let seq_num = (*ctr).wrapping_add(1);
                *ctr = seq_num;
                let peer = &*(peer_flag_ptr as *const SystemAtomicU32);
                let local = &*(local_flag.get_unchecked_mut(0) as *mut u32 as *const SystemAtomicU32);
                peer.store(seq_num, AtomicOrdering::Release);
                while local.load(AtomicOrdering::Acquire) < seq_num {}
            }
        }
    }

    /// Fused 2-GPU NVLink P2P sum of two partial embeddings + initial RMSNorm:
    ///   hidden[r, c] = local_emb[r, c] + peer_emb[r, c]
    ///   out[r, c] = (hidden[r, c] * inv_rms) * weight[c]
    /// Grid: (n_rows,), Block: (512,)
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            hidden_dim > 0,
            hidden.len() >= n_rows * hidden_dim,
            local_emb.len() >= n_rows * hidden_dim,
            out.len() >= n_rows * hidden_dim,
            weight.len() >= hidden_dim,
        ),
    )]
    pub fn p2p_embed_sum_rmsnorm<T: FloatElem>(
        mut hidden: DisjointSlice<T>,
        local_emb: &[T],
        peer_emb_ptr: u64,
        weight: &[T],
        mut out: DisjointSlice<T>,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
        let row = thread::blockIdx_x();
        if row >= n_rows {
            return;
        }
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let row_base = (row as usize) * (hidden_dim as usize);
        let peer_ptr = peer_emb_ptr as *const T;

        let mut local_sum = 0.0f32;
        let mut c = tid;
        while c < hidden_dim {
            let idx = row_base + c as usize;
            let v = unsafe {
                (*local_emb.get_unchecked(idx)).to_f32() + (*peer_ptr.add(idx)).to_f32()
            };
            unsafe {
                *hidden.get_unchecked_mut(idx) = T::from_f32(v);
            }
            local_sum += v * v;
            c += bdim;
        }

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        local_sum = warp_reduce_sum(local_sum);
        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_sum);
            }
        }
        thread::sync_threads();

        if warp::warp_id() == 0 {
            let mut global_sum = if warp::lane_id() < bdim.div_ceil(32) {
                unsafe { smem.add(warp::lane_id() as usize).read() }
            } else {
                0.0
            };
            global_sum = warp_reduce_sum(global_sum);
            if tid == 0 {
                let inv_rms = 1.0 / (global_sum / (hidden_dim as f32) + eps).sqrt();
                unsafe {
                    smem.write(inv_rms);
                }
            }
        }
        thread::sync_threads();

        let inv_rms = unsafe { smem.read() };

        c = tid;
        while c < hidden_dim {
            let idx = row_base + c as usize;
            unsafe {
                let r = (*hidden.get_unchecked_mut(idx)).to_f32();
                *out.get_unchecked_mut(idx) =
                    T::from_f32((r * inv_rms) * (*weight.get_unchecked(c as usize)).to_f32());
            }
            c += bdim;
        }
    }

    /// Fused 2-GPU NVLink P2P AllReduce + Residual Add + RMSNorm:
    ///   residual[r, c] += local_delta[r, c] + peer_delta[r, c]
    ///   out[r, c] = (residual[r, c] * inv_rms) * weight[c]
    ///
    /// Grid: (n_rows,), Block: (512,)
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            hidden_dim > 0,
            residual.len() >= n_rows * hidden_dim,
            local_delta.len() >= n_rows * hidden_dim,
            out.len() >= n_rows * hidden_dim,
            weight.len() >= hidden_dim,
        ),
    )]
    pub fn p2p_add2_rmsnorm<T: FloatElem>(
        mut residual: DisjointSlice<T>,
        local_delta: &[T],
        peer_delta_ptr: u64,
        weight: &[T],
        mut out: DisjointSlice<T>,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
        let row = thread::blockIdx_x();
        if row >= n_rows {
            return;
        }
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let row_base = (row as usize) * (hidden_dim as usize);
        let peer_ptr = peer_delta_ptr as *const T;

        let mut local_sum = 0.0f32;
        if core::mem::size_of::<T>() == 2 && (hidden_dim & 3) == 0 {
            let h4 = hidden_dim >> 2;
            let mut c4 = tid;
            while c4 < h4 {
                let idx = row_base + ((c4 << 2) as usize);
                unsafe {
                    let rw = *(residual.get_unchecked_mut(idx) as *mut T as *const u64);
                    let lw = *(local_delta.as_ptr().add(idx) as *const u64);
                    let pw = *(peer_ptr.add(idx) as *const u64);
                    let (r0, r1, r2, r3) = unpack_bf16x4(rw);
                    let (l0, l1, l2, l3) = unpack_bf16x4(lw);
                    let (p0, p1, p2, p3) = unpack_bf16x4(pw);
                    let v0 = r0 + l0 + p0;
                    let v1 = r1 + l1 + p1;
                    let v2 = r2 + l2 + p2;
                    let v3 = r3 + l3 + p3;
                    *(residual.get_unchecked_mut(idx) as *mut T as *mut u64) =
                        pack_bf16x4(v0, v1, v2, v3);
                    local_sum += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                }
                c4 += bdim;
            }
        } else {
            let mut c = tid;
            while c < hidden_dim {
                let idx = row_base + c as usize;
                let v = unsafe {
                    (*residual.get_unchecked_mut(idx)).to_f32()
                        + (*local_delta.get_unchecked(idx)).to_f32()
                        + (*peer_ptr.add(idx)).to_f32()
                };
                unsafe {
                    *residual.get_unchecked_mut(idx) = T::from_f32(v);
                }
                local_sum += v * v;
                c += bdim;
            }
        }

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        local_sum = warp_reduce_sum(local_sum);
        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_sum);
            }
        }
        thread::sync_threads();

        if warp::warp_id() == 0 {
            let mut global_sum = if warp::lane_id() < bdim.div_ceil(32) {
                unsafe { smem.add(warp::lane_id() as usize).read() }
            } else {
                0.0
            };
            global_sum = warp_reduce_sum(global_sum);
            if tid == 0 {
                let inv_rms = 1.0 / (global_sum / (hidden_dim as f32) + eps).sqrt();
                unsafe {
                    smem.write(inv_rms);
                }
            }
        }
        thread::sync_threads();

        let inv_rms = unsafe { smem.read() };

        if core::mem::size_of::<T>() == 2 && (hidden_dim & 3) == 0 {
            let h4 = hidden_dim >> 2;
            let mut c4 = tid;
            while c4 < h4 {
                let col = (c4 << 2) as usize;
                let idx = row_base + col;
                unsafe {
                    let rw = *(residual.get_unchecked_mut(idx) as *mut T as *const u64);
                    let ww = *(weight.as_ptr().add(col) as *const u64);
                    let (r0, r1, r2, r3) = unpack_bf16x4(rw);
                    let (w0, w1, w2, w3) = unpack_bf16x4(ww);
                    *(out.get_unchecked_mut(idx) as *mut T as *mut u64) = pack_bf16x4(
                        (r0 * inv_rms) * w0,
                        (r1 * inv_rms) * w1,
                        (r2 * inv_rms) * w2,
                        (r3 * inv_rms) * w3,
                    );
                }
                c4 += bdim;
            }
        } else {
            let mut c = tid;
            while c < hidden_dim {
                let idx = row_base + c as usize;
                unsafe {
                    let r = (*residual.get_unchecked_mut(idx)).to_f32();
                    *out.get_unchecked_mut(idx) =
                        T::from_f32((r * inv_rms) * (*weight.get_unchecked(c as usize)).to_f32());
                }
                c += bdim;
            }
        }
    }

    /// High-bandwidth 128-bit (`u128`, 8x BF16 per load) BF16 GEMV for `m = 1`:
    ///   Y[0, n] = sum_{k=0..K} X[0, k] * W[n, k]
    ///
    /// Grid: (N.div_ceil(4),), Block: (128,) (4 warps per block = 4 output rows/block).
    /// Requires `K % 256 == 0`.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (
            n > 0,
            k > 0,
            x.len() >= k,
            w.len() >= n * k,
            y.len() >= n,
        ),
    )]
    pub fn bf16_gemv_vec8(
        x: &[Bf16],
        w: &[Bf16],
        mut y: DisjointSlice<Bf16>,
        n: u32,
        k: u32,
    ) {
        let row = thread::blockIdx_x() * 4 + warp::warp_id();
        if row >= n {
            return;
        }
        let lane = warp::lane_id() as usize;
        let k_usize = k as usize;
        let w_row_ptr = unsafe { w.as_ptr().add((row as usize) * k_usize) };
        let x_ptr = x.as_ptr();

        let mut acc = 0.0f32;
        let mut col = lane * 8;
        while col < k_usize {
            unsafe {
                let xv = *(x_ptr.add(col) as *const u128);
                let wv = *(w_row_ptr.add(col) as *const u128);
                let x_lo = xv as u64;
                let x_hi = (xv >> 64) as u64;
                let w_lo = wv as u64;
                let w_hi = (wv >> 64) as u64;

                let (x0, x1, x2, x3) = unpack_bf16x4(x_lo);
                let (w0, w1, w2, w3) = unpack_bf16x4(w_lo);
                acc += x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;

                let (x4, x5, x6, x7) = unpack_bf16x4(x_hi);
                let (w4, w5, w6, w7) = unpack_bf16x4(w_hi);
                acc += x4 * w4 + x5 * w5 + x6 * w6 + x7 * w7;
            }
            col += 256;
        }

        let sum = warp_reduce_sum(acc);
        if lane == 0 {
            unsafe {
                *y.get_unchecked_mut(row as usize) = Bf16::from_f32(sum);
            }
        }
    }

    /// Pack Q from `[q_len, n_q, hd]` (starting at `q_tok_offset`) into `[n_kv, group_size * q_len, hd]`
    /// for Tensor Core strided-batched prefill GEMM.
    /// Grid: (q_len, n_q), Block: (32, 1) (each thread copies 4 BF16s = u64 for hd=128).
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (head_dim == 128, n_q_heads > 0, n_kv_heads > 0),
    )]
    pub fn pack_q_tc_prefill(
        q_in: &[Bf16],
        mut q_out: DisjointSlice<Bf16, thread::Index2D<1>>,
        q_tok_offset: u32,
        q_len: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) {
        let t = thread::blockIdx_x() as usize;
        let qh = thread::blockIdx_y() as usize;
        let lane = thread::threadIdx_x() as usize;
        if t >= q_len as usize || qh >= n_q_heads as usize {
            return;
        }
        let hd = head_dim as usize;
        let group = (n_q_heads / n_kv_heads) as usize;
        let kvh = qh / group;
        let g = qh % group;
        let src_idx = (((q_tok_offset as usize) + t) * (n_q_heads as usize) + qh) * hd + lane * 4;
        let dst_idx = ((kvh * group + g) * (q_len as usize) + t) * hd + lane * 4;
        unsafe {
            let v = *(q_in.as_ptr().add(src_idx) as *const u64);
            *(q_out.get_unchecked_mut(dst_idx) as *mut Bf16 as *mut u64) = v;
        }
    }

    /// Pack K and V for one sequence `seq_id` from KV cache `[max_seqs, max_seq_len, n_kv, hd]`
    /// into `[n_kv, kv_len, hd]` for Tensor Core strided-batched prefill GEMM.
    /// Grid: (kv_len, n_kv), Block: (32, 1)
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (head_dim == 128, n_kv_heads > 0),
    )]
    pub fn pack_kv_tc_prefill(
        k_cache: &[Bf16],
        v_cache: &[Bf16],
        mut k_out: DisjointSlice<Bf16, thread::Index2D<1>>,
        mut v_out: DisjointSlice<Bf16, thread::Index2D<1>>,
        seq_id: u32,
        kv_len: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
    ) {
        let s = thread::blockIdx_x() as usize;
        let kvh = thread::blockIdx_y() as usize;
        let lane = thread::threadIdx_x() as usize;
        if s >= kv_len as usize || kvh >= n_kv_heads as usize {
            return;
        }
        let hd = head_dim as usize;
        let src_idx = (((seq_id as usize) * (max_seq_len as usize) + s) * (n_kv_heads as usize) + kvh)
            * hd
            + lane * 4;
        let dst_idx = (kvh * (kv_len as usize) + s) * hd + lane * 4;
        unsafe {
            let kv = *(k_cache.as_ptr().add(src_idx) as *const u64);
            let vv = *(v_cache.as_ptr().add(src_idx) as *const u64);
            *(k_out.get_unchecked_mut(dst_idx) as *mut Bf16 as *mut u64) = kv;
            *(v_out.get_unchecked_mut(dst_idx) as *mut Bf16 as *mut u64) = vv;
        }
    }

    /// In-place causal softmax on Tensor Core prefill score matrix `S[n_q, q_len, kv_len]`.
    /// Each row `(qh, t)` has query position `q_pos = q_pos_start + t`, masking `c > q_pos`.
    /// Grid: (n_q * q_len,), Block: (256,)
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (q_len > 0, kv_len > 0),
    )]
    pub fn causal_softmax_bf16(
        mut scores: DisjointSlice<Bf16>,
        q_pos_start: u32,
        q_len: u32,
        kv_len: u32,
        n_q_heads: u32,
    ) {
        let row = thread::blockIdx_x();
        let total_rows = n_q_heads * q_len;
        if row >= total_rows {
            return;
        }
        let t = row % q_len;
        let max_c = (q_pos_start + t + 1).min(kv_len);
        let tid = thread::threadIdx_x();
        let bdim = thread::blockDim_x();
        let row_base = (row as usize) * (kv_len as usize);

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        // 1. Find row max over 0..max_c
        let mut local_max = f32::NEG_INFINITY;
        let mut c = tid;
        while c < max_c {
            let v = unsafe { (*scores.get_unchecked_mut(row_base + c as usize)).to_f32() };
            if v > local_max {
                local_max = v;
            }
            c += bdim;
        }
        // Warp max
        for off in [16u32, 8, 4, 2, 1] {
            local_max = local_max.max(warp::shuffle_xor_f32(local_max, off));
        }
        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_max);
            }
        }
        thread::sync_threads();
        if warp::warp_id() == 0 {
            let mut gm = if warp::lane_id() < bdim.div_ceil(32) {
                unsafe { smem.add(warp::lane_id() as usize).read() }
            } else {
                f32::NEG_INFINITY
            };
            for off in [16u32, 8, 4, 2, 1] {
                gm = gm.max(warp::shuffle_xor_f32(gm, off));
            }
            if tid == 0 {
                unsafe {
                    smem.write(gm);
                }
            }
        }
        thread::sync_threads();
        let row_max = unsafe { smem.read() };

        // 2. Compute exp(x - row_max) and sum; zero out masked positions c >= max_c
        let mut local_sum = 0.0f32;
        c = tid;
        while c < kv_len {
            let idx = row_base + c as usize;
            if c < max_c {
                let v = unsafe { (*scores.get_unchecked_mut(idx)).to_f32() };
                let e = ((v - row_max) * core::f32::consts::LOG2_E).exp2();
                local_sum += e;
                unsafe {
                    *scores.get_unchecked_mut(idx) = Bf16::from_f32(e);
                }
            } else {
                unsafe {
                    *scores.get_unchecked_mut(idx) = Bf16::from_bits(0);
                }
            }
            c += bdim;
        }
        local_sum = warp_reduce_sum(local_sum);
        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_sum);
            }
        }
        thread::sync_threads();
        if warp::warp_id() == 0 {
            let mut gs = if warp::lane_id() < bdim.div_ceil(32) {
                unsafe { smem.add(warp::lane_id() as usize).read() }
            } else {
                0.0
            };
            gs = warp_reduce_sum(gs);
            if tid == 0 {
                unsafe {
                    smem.write(1.0 / gs);
                }
            }
        }
        thread::sync_threads();
        let inv_sum = unsafe { smem.read() };

        // 3. Normalize active columns
        c = tid;
        while c < max_c {
            let idx = row_base + c as usize;
            unsafe {
                let e = (*scores.get_unchecked_mut(idx)).to_f32();
                *scores.get_unchecked_mut(idx) = Bf16::from_f32(e * inv_sum);
            }
            c += bdim;
        }
    }

    /// Unpack O from `[n_kv, group_size * q_len, hd]` back to `[q_len, n_q, hd]` at `q_tok_offset`.
    /// Grid: (q_len, n_q), Block: (32, 1)
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (head_dim == 128, n_q_heads > 0, n_kv_heads > 0),
    )]
    pub fn unpack_o_tc_prefill(
        o_in: &[Bf16],
        mut o_out: DisjointSlice<Bf16, thread::Index2D<1>>,
        q_tok_offset: u32,
        q_len: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) {
        let t = thread::blockIdx_x() as usize;
        let qh = thread::blockIdx_y() as usize;
        let lane = thread::threadIdx_x() as usize;
        if t >= q_len as usize || qh >= n_q_heads as usize {
            return;
        }
        let hd = head_dim as usize;
        let group = (n_q_heads / n_kv_heads) as usize;
        let kvh = qh / group;
        let g = qh % group;
        let src_idx = ((kvh * group + g) * (q_len as usize) + t) * hd + lane * 4;
        let dst_idx = (((q_tok_offset as usize) + t) * (n_q_heads as usize) + qh) * hd + lane * 4;
        unsafe {
            let v = *(o_in.as_ptr().add(src_idx) as *const u64);
            *(o_out.get_unchecked_mut(dst_idx) as *mut Bf16 as *mut u64) = v;
        }
    }

    /// Fused 2-GPU NVLink P2P AllReduce + Residual Add (for final layer of a stage).
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (dst.len() >= n_elems, local_src.len() >= n_elems),
    )]
    pub fn p2p_add2_inplace_n<T: FloatElem>(
        mut dst: DisjointSlice<T>,
        local_src: &[T],
        peer_src_ptr: u64,
        n_elems: u32,
    ) {
        let i = thread::index_1d().get();
        if i < n_elems as usize {
            let peer_ptr = peer_src_ptr as *const T;
            unsafe {
                let d = (*dst.get_unchecked_mut(i)).to_f32()
                    + (*local_src.get_unchecked(i)).to_f32()
                    + (*peer_ptr.add(i)).to_f32();
                *dst.get_unchecked_mut(i) = T::from_f32(d);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::kv_chunks;
    #[test]
    fn kv_split_respects_work_and_storage_bounds() {
        assert_eq!(kv_chunks(1, 16, 120, 1_000_000), 1);
        assert_eq!(kv_chunks(1, 16, 8192, 512*264), 32);
        assert_eq!(kv_chunks(1, 16, 8192, 16*3*264), 3);
        assert_eq!(kv_chunks(1, 16, 8192, 4), 1);
        assert_eq!(kv_chunks(8, 64, 8192, 16_000_000), 1);
        for m in 1..16 {
            for heads in [8, 12, 16, 32, 64, 96] {
                for storage in [0, 1000, 40000, 500000] {
                    let n = kv_chunks(m, heads, 4001, storage);
                    assert!(n==1 || n*m*heads*264 <= storage);
                }
            }
        }
    }
}
