use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
pub fn swiglu_elem<T: FloatElem>(gate: T, up: T) -> T {
    let g = gate.to_f32();
    let silu = g / (1.0f32 + (-g).exp());
    T::from_f32(silu * up.to_f32())
}
