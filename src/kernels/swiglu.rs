//! Standalone SwiGLU activation kernel (`silu(gate) * up`).

use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::kernel;

    /// Fused SwiGLU over packed `[gate, up]` BF16 rows of width `2 * intermediate_dim`.
    #[kernel]
    #[allow(unused_variables)]
    pub fn swiglu_bf16(gate_up: *const u16, out: *mut u16, n_tokens: u32, intermediate_dim: u32) {}
}
