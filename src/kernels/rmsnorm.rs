use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    use crate::dtype::FloatElem;

    #[kernel]
    #[allow(unused_variables)]
    pub fn rmsnorm<T: FloatElem>(
        x: *const T,
        weight: *const T,
        out: *mut T,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
    }
}
