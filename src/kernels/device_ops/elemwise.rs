use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
#[allow(unused_variables)]
pub fn add_elem<T: FloatElem>(a: T, b: T) -> T {
    T::from_f32(a.to_f32() + b.to_f32())
}
