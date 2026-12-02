use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    use crate::dtype::FloatElem;

    #[kernel]
    #[allow(unused_variables)]
    pub fn swiglu<T: FloatElem>(
        gate_up: *const T,
        out: *mut T,
        n_tokens: u32,
        intermediate_dim: u32,
    ) {
    }
}
