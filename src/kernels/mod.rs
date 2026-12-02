pub mod attention;
pub mod device_ops;
pub mod elemwise;
pub mod rmsnorm;
pub mod rope;
pub mod swiglu;

use std::sync::Arc;

use cuda_core::{CudaContext, CudaModule};
use cuda_host::EmbeddedModuleError;

/// Load this crate's embedded `cuda-oxide` PTX/cubin bundle once for `ctx`.
///
/// Consumers bind only the individual kernel modules they need via
/// `<kernel_mod>::gpu::from_module(Arc::clone(&module))`.
pub fn load_module(ctx: &Arc<CudaContext>) -> Result<Arc<CudaModule>, EmbeddedModuleError> {
    // Loading through a `#[cuda_module]` keeps `libchug.rlib`'s embedded
    // artifact anchor linked into downstream binaries.
    Ok(Arc::clone(elemwise::gpu::load(ctx)?.as_cuda_module()))
}
