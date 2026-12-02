use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
#[allow(unused_variables)]
pub fn gqa_head<T: FloatElem>(
    q: *const T,
    k_cache: *const T,
    v_cache: *const T,
    out: *mut T,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
) {
}
