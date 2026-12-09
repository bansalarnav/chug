use cuda_core::DeviceCopy;
use cuda_device::DeviceRepr;
use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bf16(pub u16);

impl Bf16 {
    #[inline(always)]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[inline(always)]
    pub fn from_f32(value: f32) -> Self {
        Self(f32_to_bf16_rne(value))
    }

    #[inline(always)]
    pub fn to_f32(self) -> f32 {
        bf16_to_f32(self.0)
    }
}

// SAFETY: transparent over `u16`, valid for all bit patterns, no drop glue.
unsafe impl DeviceCopy for Bf16 {}
unsafe impl DeviceRepr<u16> for Bf16 {}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    #[inline(always)]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[inline(always)]
    pub fn from_f32(value: f32) -> Self {
        Self((value as f16).to_bits())
    }

    #[inline(always)]
    pub fn to_f32(self) -> f32 {
        f16::from_bits(self.0) as f32
    }
}

// SAFETY: transparent over `u16`, valid for all bit patterns, no drop glue.
unsafe impl DeviceCopy for F16 {}
unsafe impl DeviceRepr<u16> for F16 {}

pub trait FloatElem: Copy + Default + DeviceCopy {
    fn to_f32(self) -> f32;
    fn from_f32(value: f32) -> Self;
}

impl FloatElem for Bf16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        Bf16::to_f32(self)
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        Bf16::from_f32(value)
    }
}

impl FloatElem for F16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        F16::to_f32(self)
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        F16::from_f32(value)
    }
}

impl FloatElem for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        value
    }
}
