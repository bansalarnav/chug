//! Device-side causal GQA attention primitives (online softmax, QK dot, PV accumulate).

use cuda_device::device;

/// Compute causal attention for a single query head against its KV head slice.
#[device]
#[allow(unused_variables)]
pub fn gqa_head_bf16(
    q: *const u16,
    k_cache: *const u16,
    v_cache: *const u16,
    out: *mut u16,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
) {
}
