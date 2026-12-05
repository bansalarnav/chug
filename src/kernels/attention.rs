use cuda_device::cuda_module;

#[cuda_module]
#[allow(clippy::too_many_arguments)]
pub mod gpu {

    use cuda_device::{DisjointSlice, kernel, thread};

    use crate::dtype::FloatElem;

    // Launch Config -
    //      - Grid - (n_q_tokens, n_q_heads)
    //      - Block Size - (head_dim)
    #[kernel]
    pub fn gqa_attention<T: FloatElem>(
        q: &[T],
        k_cache: &[T],
        v_cache: &[T],
        mut out: DisjointSlice<T>,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_q_tokens: u32,
        past_len: u32,
        scale: f32,
    ) {
        let token_idx = thread::blockIdx_x();
        let q_head_idx = thread::blockIdx_y();

        let group_size = n_q_heads / n_kv_heads;
        let k_head_idx = q_head_idx / group_size;

        let hidden_dim = n_q_heads * head_dim;
        let d = thread::threadIdx_x();

        let q_idx = (((token_idx * hidden_dim) + (q_head_idx * head_dim)) + d) as usize;
        let q_d = q[q_idx].to_f32();

        // let kv_idx = (((token_idx * hidden_dim) + (k_head_idx * head_dim)) + d) as usize;
        // let k_d = k_cache[kv_idx].to_f32();
        // let v_d = v_cache[kv_idx].to_f32();
    }
}
