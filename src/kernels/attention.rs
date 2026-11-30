//! Standalone causal GQA attention kernel.

use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    /// Causal grouped-query attention over BF16 Q and KV cache tensors.
    #[kernel]
    #[allow(unused_variables, clippy::too_many_arguments)]
    pub fn gqa_attention_bf16(
        q: *const u16,
        k_cache: *const u16,
        v_cache: *const u16,
        out: *mut u16,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        seq_len: u32,
        scale: f32,
    ) {
    }
}
