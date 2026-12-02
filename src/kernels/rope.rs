use cuda_device::cuda_module;

#[cuda_module]
#[allow(clippy::too_many_arguments)]
pub mod gpu {
    use cuda_device::kernel;

    use crate::dtype::FloatElem;

    #[kernel]
    #[allow(unused_variables)]
    pub fn rope_neox<T: FloatElem>(
        q: *mut T,
        k: *mut T,
        positions: *const i64,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        theta: f32,
    ) {
    }
}
