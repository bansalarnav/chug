//! Pure `cuda-oxide` GPU kernels (model-agnostic, swappable).
//!
//! Layout:
//! - [`device_ops`]: shared `#[device]` GPU primitives reusable across both
//!   standalone kernels here and future model-specific megakernels.
//! - Top-level kernel modules ([`rmsnorm`], [`rope`], [`attention`], [`swiglu`],
//!   [`elemwise`]): thin standalone `#[kernel]` entry points.

pub mod attention;
pub mod device_ops;
pub mod elemwise;
pub mod rmsnorm;
pub mod rope;
pub mod swiglu;

use std::sync::Arc;

use cuda_core::{CudaContext, CudaModule};
use cuda_host::EmbeddedModuleError;

/// Loaded CUDA kernel handles for a single GPU [`CudaContext`].
///
/// All kernel modules share one underlying [`CudaModule`] loaded once per GPU.
#[derive(Clone, Debug)]
pub struct Kernels {
    module: Arc<CudaModule>,
    pub rmsnorm: rmsnorm::gpu::LoadedModule,
    pub rope: rope::gpu::LoadedModule,
    pub attention: attention::gpu::LoadedModule,
    pub swiglu: swiglu::gpu::LoadedModule,
    pub elemwise: elemwise::gpu::LoadedModule,
}

impl Kernels {
    /// Load the embedded `cuda-oxide` PTX/cubin bundle once for `ctx` and bind
    /// all standalone kernel entry points.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, EmbeddedModuleError> {
        let elemwise = elemwise::gpu::load(ctx)?;
        let module = Arc::clone(elemwise.as_cuda_module());

        let rmsnorm = rmsnorm::gpu::from_module(Arc::clone(&module))
            .map_err(EmbeddedModuleError::Driver)?;
        let rope =
            rope::gpu::from_module(Arc::clone(&module)).map_err(EmbeddedModuleError::Driver)?;
        let attention = attention::gpu::from_module(Arc::clone(&module))
            .map_err(EmbeddedModuleError::Driver)?;
        let swiglu =
            swiglu::gpu::from_module(Arc::clone(&module)).map_err(EmbeddedModuleError::Driver)?;

        Ok(Self {
            module,
            rmsnorm,
            rope,
            attention,
            swiglu,
            elemwise,
        })
    }

    /// Returns the shared underlying [`CudaModule`] for this GPU context.
    pub fn as_cuda_module(&self) -> &Arc<CudaModule> {
        &self.module
    }
}
