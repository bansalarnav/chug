use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
#[allow(unused_variables)]
pub fn rmsnorm_row<T: FloatElem>(
    x: *const T,
    weight: *const T,
    out: *mut T,
    hidden_dim: u32,
    eps: f32,
) {
}
