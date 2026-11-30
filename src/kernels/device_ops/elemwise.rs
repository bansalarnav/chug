//! Device-side elementwise primitives (residual add, later embed/argmax/dequant).

use cuda_device::device;

/// Add two BF16 values (raw `u16` bits) in FP32 and return raw BF16 bits.
#[device]
#[allow(unused_variables)]
pub fn add_bf16(a_bits: u16, b_bits: u16) -> u16 {
    0
}
