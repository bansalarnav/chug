//! Standalone NeoX half-split RoPE kernel applied in-place to Q and K.

use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    /// Apply NeoX half-split RoPE in-place to `q` and `k` for `n_tokens`.
    #[kernel]
    #[allow(unused_variables, clippy::too_many_arguments)]
    pub fn rope_neox_bf16(
        q: *mut u16,
        k: *mut u16,
        positions: *const i64,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        theta: f32,
    ) {
    }
}
