//! Device-side SwiGLU primitives (`silu(gate) * up`).

use cuda_device::device;

/// Compute `silu(gate) * up` for one BF16 element pair in FP32 and return raw BF16 bits.
#[device]
#[allow(unused_variables)]
pub fn swiglu_elem_bf16(gate_bits: u16, up_bits: u16) -> u16 {
    0
}
