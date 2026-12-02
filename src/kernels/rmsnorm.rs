use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::{DisjointSlice, kernel};

    use crate::dtype::FloatElem;

    #[kernel]
    #[allow(unused_variables)]
    pub fn rmsnorm<T: FloatElem>(
        x: &[T],
        weight: &[T],
        out: DisjointSlice<T>,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
    }
}
