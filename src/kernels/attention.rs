use cuda_device::cuda_module;

#[cuda_module]
#[allow(clippy::too_many_arguments)]
pub mod gpu {

    use cuda_device::{
        kernel, launch_bounds, launch_contract, thread, warp, DisjointSlice, SharedArray,
    };

    use crate::dtype::FloatElem;

    fn warp_reduce_sum(mut val: f32) -> f32 {
        val += warp::shuffle_xor_f32(val, 16);
        val += warp::shuffle_xor_f32(val, 8);
        val += warp::shuffle_xor_f32(val, 4);
        val += warp::shuffle_xor_f32(val, 2);
        val += warp::shuffle_xor_f32(val, 1);
        val
    }

    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 2,
        dynamic_shared = 0,
        requires = (
            n_kv_heads > 0,
            head_dim > 0,
            q.len() >= n_q_tokens * n_q_heads * head_dim,
            out.len() >= n_q_tokens * n_q_heads * head_dim,
            k_cache.len() >= (past_len + n_q_tokens) * n_kv_heads * head_dim,
            v_cache.len() >= (past_len + n_q_tokens) * n_kv_heads * head_dim,
        ),
    )]
    pub fn gqa_attention<T: FloatElem>(
        q: &[T],
        k_cache: &[T],
        v_cache: &[T],
        mut out: DisjointSlice<T, thread::Index2D<1>>,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_q_tokens: u32,
        past_len: u32,
        scale: f32,
    ) {
        let token_idx = thread::blockIdx_x();
        let q_head_idx = thread::blockIdx_y();
        let d = thread::threadIdx_x();
        if token_idx >= n_q_tokens || q_head_idx >= n_q_heads {
            return;
        }
        let in_bounds = d < head_dim;

        let group_size = n_q_heads / n_kv_heads;
        let k_head_idx = q_head_idx / group_size;

        let q_stride = (n_q_heads * head_dim) as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let q_idx = (token_idx as usize) * q_stride
            + (q_head_idx as usize) * (head_dim as usize)
            + (d as usize);
        let q_d = if in_bounds { q[q_idx].to_f32() } else { 0.0 };

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        let lane = warp::lane_id();
        let warp_id = warp::warp_id();
        let num_warps = thread::blockDim_x().div_ceil(32);

        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut acc_d = 0.0f32;

        let kv_head_offset = (k_head_idx as usize) * (head_dim as usize) + (d as usize);
        for s in 0..=(past_len + token_idx) {
            let (k_d, v_d) = if in_bounds {
                let kv_idx = (s as usize) * kv_stride + kv_head_offset;
                (k_cache[kv_idx].to_f32(), v_cache[kv_idx].to_f32())
            } else {
                (0.0, 0.0)
            };

            let warp_sum = warp_reduce_sum(q_d * k_d);
            if lane == 0 {
                unsafe {
                    smem.add(warp_id as usize).write(warp_sum);
                }
            }
            thread::sync_threads();

            if warp_id == 0 {
                let mut dot = if lane < num_warps {
                    unsafe { smem.add(lane as usize).read() }
                } else {
                    0.0
                };
                dot = warp_reduce_sum(dot);
                if lane == 0 {
                    unsafe {
                        smem.write(dot * scale);
                    }
                }
            }
            thread::sync_threads();

            let score = unsafe { smem.read() };
            thread::sync_threads();

            let new_m = m.max(score);
            let rescale = if l == 0.0 { 0.0 } else { (m - new_m).exp() };
            let w = (score - new_m).exp();
            l = l * rescale + w;
            acc_d = acc_d * rescale + w * v_d;
            m = new_m;
        }

        if in_bounds {
            // SAFETY: Each (token_idx, q_head_idx, d) uniquely owns one element of `out`.
            unsafe {
                *out.get_unchecked_mut(q_idx) = T::from_f32(acc_d / l);
            }
        }
    }
}

