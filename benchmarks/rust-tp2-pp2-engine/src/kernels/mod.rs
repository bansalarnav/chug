pub mod attention;
pub mod cuda_ffi;
pub mod device_ops;
pub mod elemwise;
pub mod fused;
pub mod rmsnorm;
pub mod rope;
pub mod swiglu;

use std::sync::Arc;

use cuda_core::{CudaContext, CudaModule};
use cuda_host::EmbeddedModuleError;

unsafe extern "C" {
    static cuda_oxide_artifact_anchor_246e25db_chug_0_1_0: u8;
}

/// Load this crate's embedded `cuda-oxide` PTX/cubin bundle once for `ctx`.
///
/// Explicitly references `cuda-oxide`'s artifact anchor symbol so the linker
/// always retains `.oxart` from `libchug.rlib` regardless of CGU partitioning.
pub fn load_module(ctx: &Arc<CudaContext>) -> Result<Arc<CudaModule>, EmbeddedModuleError> {
    std::hint::black_box(unsafe { &cuda_oxide_artifact_anchor_246e25db_chug_0_1_0 });
    // SAFETY: All kernel modules in this crate are compiled from this binary's
    // own `cuda-oxide` artifact bundle and match their declared contracts.
    Ok(Arc::clone(unsafe { fused::gpu::load(ctx)? }.as_cuda_module()))
}
