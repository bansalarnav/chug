use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
#[allow(unused_variables)]
pub fn swiglu_elem<T: FloatElem>(gate: T, up: T) -> T {
    T::default()
}
