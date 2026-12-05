use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};

    use crate::{dtype::FloatElem, kernels::device_ops::elemwise::add_elem};

    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (dst.len() == src.len()),
    )]
    pub fn add_inplace<T: FloatElem>(mut dst: DisjointSlice<T>, src: &[T]) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(dst_elem) = dst.get_mut(idx) {
            *dst_elem = add_elem(*dst_elem, src[i]);
        }
    }
}
