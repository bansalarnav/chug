//! Reusable `#[device]` GPU primitives shared by standalone kernels in
//! [`super`] and future model-specific megakernels.

pub mod attention;
pub mod elemwise;
pub mod rmsnorm;
pub mod rope;
pub mod swiglu;
