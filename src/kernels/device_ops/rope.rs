use cuda_device::device;

use crate::dtype::FloatElem;

#[device]
pub fn rope_neox_pair<T: FloatElem>(lo: T, hi: T, cos: f32, sin: f32) -> (T, T) {
    let lo_f = lo.to_f32();
    let hi_f = hi.to_f32();
    let new_lo = lo_f * cos - hi_f * sin;
    let new_hi = hi_f * cos + lo_f * sin;

    (T::from_f32(new_lo), T::from_f32(new_hi))
}
