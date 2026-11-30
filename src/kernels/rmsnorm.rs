//! Standalone RMSNorm kernel (covers hidden dim and per-head QK-norm).

use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    /// RMSNorm over `n_rows` contiguous BF16 rows of length `hidden_dim`.
    #[kernel]
    #[allow(unused_variables)]
    pub fn rmsnorm_bf16(
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        n_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) {
    }
}
