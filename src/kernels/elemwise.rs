use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    use crate::dtype::FloatElem;

    #[kernel]
    #[allow(unused_variables)]
    pub fn add_inplace<T: FloatElem>(dst: *mut T, src: *const T, n_elems: u32) {}
}
