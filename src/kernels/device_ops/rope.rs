use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
#[allow(unused_variables)]
pub fn rope_neox_pair<T: FloatElem>(lo: *mut T, hi: *mut T, cos: f32, sin: f32) {}
