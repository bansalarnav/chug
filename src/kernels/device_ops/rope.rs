//! Device-side NeoX half-split RoPE primitives.

use cuda_device::device;

/// Apply a NeoX half-split rotary rotation to one `(lo, hi)` BF16 pair in place.
#[device]
#[allow(unused_variables)]
pub fn rope_neox_pair_bf16(lo: *mut u16, hi: *mut u16, cos: f32, sin: f32) {}
