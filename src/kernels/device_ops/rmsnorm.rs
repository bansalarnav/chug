//! Device-side RMSNorm primitives (warp/block reduction + scale).

use cuda_device::device;

/// Normalize a single BF16 row (raw `u16` bits) into `out` with FP32 accumulation.
#[device]
#[allow(unused_variables)]
pub fn rmsnorm_row_bf16(
    x: *const u16,
    weight: *const u16,
    out: *mut u16,
    hidden_dim: u32,
    eps: f32,
) {
}
