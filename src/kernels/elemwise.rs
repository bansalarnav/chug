use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::{DisjointSlice, kernel, thread};

    use crate::{dtype::FloatElem, kernels::device_ops::elemwise::add_elem};

    #[kernel]
    pub fn add_inplace<T: FloatElem>(mut dst: DisjointSlice<T>, src: &[T]) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(dst_elem) = dst.get_mut(idx) {
            *dst_elem = add_elem(*dst_elem, src[i]);
        }
    }
}
