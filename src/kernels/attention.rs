use cuda_device::cuda_module;

#[cuda_module]
#[allow(clippy::too_many_arguments)]
pub mod gpu {
    use cuda_device::kernel;

    use crate::dtype::FloatElem;

    #[kernel]
    #[allow(unused_variables)]
    pub fn gqa_attention<T: FloatElem>(
        q: *const T,
        k_cache: *const T,
        v_cache: *const T,
        out: *mut T,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        seq_len: u32,
        scale: f32,
    ) {
    }
}
