//! Standalone elementwise kernels (residual add; later embed lookup, argmax).

use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    /// In-place BF16 residual addition: `dst[i] += src[i]`.
    #[kernel]
    #[allow(unused_variables)]
    pub fn add_inplace_bf16(dst: *mut u16, src: *const u16, n_elems: u32) {}
}
