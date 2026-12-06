//! Thin dynamic-loading (`libloading`) FFI wrapper around `libcublas.so.13`.
//!
//! Designed around row-major linear layers (`Y[M, N] = X[M, K] @ W[N, K]^T`)
//! using FP32 accumulation (`CUBLAS_COMPUTE_32F`) on Tensor Cores.

use std::ffi::{c_int, c_void};
use std::fmt;
use std::ptr;
use std::sync::{Arc, OnceLock};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DriverError};
use libloading::Library;

use crate::dtype::{Bf16, F16, FloatElem};

// CUDA library_types.h (`cudaDataType_t`)
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;

// cublas_api.h (`cublasOperation_t`)
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CublasOp {
    N = 0,
    T = 1,
    C = 2,
}

// cublas_api.h (`cublasComputeType_t`, `cublasGemmAlgo_t`)
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT: c_int = -1;

const CUBLAS_STATUS_SUCCESS: c_int = 0;

/// Element types supported by `CublasHandle` with `CUBLAS_COMPUTE_32F`.
pub trait CublasDtype: FloatElem {
    const CUDA_DATA_TYPE: c_int;
}

impl CublasDtype for Bf16 {
    const CUDA_DATA_TYPE: c_int = CUDA_R_16BF;
}

impl CublasDtype for F16 {
    const CUDA_DATA_TYPE: c_int = CUDA_R_16F;
}

impl CublasDtype for f32 {
    const CUDA_DATA_TYPE: c_int = CUDA_R_32F;
}

#[derive(Debug)]
pub enum CublasError {
    LibraryLoad(String),
    Driver(DriverError),
    Status(c_int),
    InvalidArgs(String),
}

impl fmt::Display for CublasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryLoad(msg) => write!(f, "failed to load libcublas: {msg}"),
            Self::Driver(err) => write!(f, "CUDA driver error in cuBLAS wrapper: {err}"),
            Self::Status(code) => {
                write!(f, "cuBLAS error {} ({})", cublas_status_name(*code), code)
            }
            Self::InvalidArgs(msg) => write!(f, "invalid cuBLAS arguments: {msg}"),
        }
    }
}

impl std::error::Error for CublasError {}

impl From<DriverError> for CublasError {
    fn from(err: DriverError) -> Self {
        Self::Driver(err)
    }
}

fn cublas_status_name(code: c_int) -> &'static str {
    match code {
        0 => "CUBLAS_STATUS_SUCCESS",
        1 => "CUBLAS_STATUS_NOT_INITIALIZED",
        3 => "CUBLAS_STATUS_ALLOC_FAILED",
        7 => "CUBLAS_STATUS_INVALID_VALUE",
        8 => "CUBLAS_STATUS_ARCH_MISMATCH",
        11 => "CUBLAS_STATUS_MAPPING_ERROR",
        13 => "CUBLAS_STATUS_EXECUTION_FAILED",
        14 => "CUBLAS_STATUS_INTERNAL_ERROR",
        15 => "CUBLAS_STATUS_NOT_SUPPORTED",
        16 => "CUBLAS_STATUS_LICENSE_ERROR",
        _ => "CUBLAS_STATUS_UNKNOWN",
    }
}

fn check_status(status: c_int) -> Result<(), CublasError> {
    if status == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(CublasError::Status(status))
    }
}

type CublasHandleRaw = *mut c_void;
type CudaStreamRaw = *mut c_void;

type FnCublasCreate = unsafe extern "C" fn(*mut CublasHandleRaw) -> c_int;
type FnCublasDestroy = unsafe extern "C" fn(CublasHandleRaw) -> c_int;
type FnCublasSetStream = unsafe extern "C" fn(CublasHandleRaw, CudaStreamRaw) -> c_int;
type FnCublasGemmEx = unsafe extern "C" fn(
    CublasHandleRaw, // handle
    c_int,           // transa
    c_int,           // transb
    c_int,           // m
    c_int,           // n
    c_int,           // k
    *const c_void,   // alpha
    *const c_void,   // A
    c_int,           // Atype
    c_int,           // lda
    *const c_void,   // B
    c_int,           // Btype
    c_int,           // ldb
    *const c_void,   // beta
    *mut c_void,     // C
    c_int,           // Ctype
    c_int,           // ldc
    c_int,           // computeType
    c_int,           // algo
) -> c_int;

struct CublasLib {
    _lib: Library,
    create: FnCublasCreate,
    destroy: FnCublasDestroy,
    set_stream: FnCublasSetStream,
    gemm_ex: FnCublasGemmEx,
}

// SAFETY: Function pointers loaded from a `'static` `Library` are thread-safe to read/call.
unsafe impl Send for CublasLib {}
unsafe impl Sync for CublasLib {}

impl CublasLib {
    fn load() -> Result<&'static Self, CublasError> {
        static LIB: OnceLock<Result<CublasLib, String>> = OnceLock::new();
        let res = LIB.get_or_init(|| {
            // SAFETY: Loading NVIDIA's `libcublas` shared object with standard C ABI symbols.
            unsafe {
                let lib = Library::new("libcublas.so.13")
                    .or_else(|_| Library::new("libcublas.so"))
                    .map_err(|e| e.to_string())?;
                let create = *lib
                    .get::<FnCublasCreate>(b"cublasCreate_v2\0")
                    .map_err(|e| e.to_string())?;
                let destroy = *lib
                    .get::<FnCublasDestroy>(b"cublasDestroy_v2\0")
                    .map_err(|e| e.to_string())?;
                let set_stream = *lib
                    .get::<FnCublasSetStream>(b"cublasSetStream_v2\0")
                    .map_err(|e| e.to_string())?;
                let gemm_ex = *lib
                    .get::<FnCublasGemmEx>(b"cublasGemmEx\0")
                    .map_err(|e| e.to_string())?;
                Ok(CublasLib {
                    _lib: lib,
                    create,
                    destroy,
                    set_stream,
                    gemm_ex,
                })
            }
        });
        res.as_ref()
            .map_err(|msg| CublasError::LibraryLoad(msg.clone()))
    }
}

fn to_c_int(name: &str, value: usize) -> Result<c_int, CublasError> {
    c_int::try_from(value)
        .map_err(|_| CublasError::InvalidArgs(format!("{name}={value} overflows c_int")))
}

/// Per-GPU cuBLAS handle bound to one `CudaContext`.
///
/// Owned exclusively by one worker thread (`Send`, not `Sync`); `&mut self`
/// methods serialize stream binding and kernel launches on the handle.
pub struct CublasHandle {
    lib: &'static CublasLib,
    ctx: Arc<CudaContext>,
    raw: CublasHandleRaw,
    last_stream: CudaStreamRaw,
}

// SAFETY: A `cublasHandle_t` may be moved between threads as long as it is not
// used concurrently from multiple threads (enforced by `!Sync` + `&mut self`).
unsafe impl Send for CublasHandle {}

impl CublasHandle {
            // 1. Block-wide dot product: sum_{d = 0..head_dim} (q_d * k_d)
    /// Creates a new cuBLAS handle on `ctx`.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, CublasError> {
        let lib = CublasLib::load()?;
        ctx.bind_to_thread()?;

        let mut raw: CublasHandleRaw = ptr::null_mut();
        // SAFETY: `ctx` is bound to this thread and `raw` is a valid out-pointer.
        check_status(unsafe { (lib.create)(&mut raw) })?;

        Ok(Self {
            lib,
            ctx: Arc::clone(ctx),
            raw,
            last_stream: ptr::null_mut(),
        })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Associates `stream` with this handle (cached to avoid redundant FFI calls).
    pub fn set_stream(&mut self, stream: &CudaStream) -> Result<(), CublasError> {
        let raw_stream = stream.cu_stream() as CudaStreamRaw;
        if raw_stream != self.last_stream {
            self.ctx.bind_to_thread()?;
            // SAFETY: `self.raw` and `raw_stream` belong to `self.ctx`.
            check_status(unsafe { (self.lib.set_stream)(self.raw, raw_stream) })?;
            self.last_stream = raw_stream;
        }
        Ok(())
    }

    /// Computes row-major `Y[m, n] = X[m, k] @ W[n, k]^T` with FP32 accumulation.
    pub fn linear<T: CublasDtype>(
        &mut self,
        stream: &CudaStream,
        x: &DeviceBuffer<T>,
        w: &DeviceBuffer<T>,
        y: &mut DeviceBuffer<T>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), CublasError> {
        self.linear_scaled(stream, x, w, y, m, n, k, 1.0, 0.0)
    }

    /// Computes row-major `Y[m, n] += X[m, k] @ W[n, k]^T` with FP32 accumulation.
    pub fn linear_accum<T: CublasDtype>(
        &mut self,
        stream: &CudaStream,
        x: &DeviceBuffer<T>,
        w: &DeviceBuffer<T>,
        y: &mut DeviceBuffer<T>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), CublasError> {
        self.linear_scaled(stream, x, w, y, m, n, k, 1.0, 1.0)
    }

    /// Computes row-major `Y[m, n] = alpha * (X[m, k] @ W[n, k]^T) + beta * Y[m, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_scaled<T: CublasDtype>(
        &mut self,
        stream: &CudaStream,
        x: &DeviceBuffer<T>,
        w: &DeviceBuffer<T>,
        y: &mut DeviceBuffer<T>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), CublasError> {
        let need_x = m
            .checked_mul(k)
            .ok_or_else(|| CublasError::InvalidArgs("m * k overflow".into()))?;
        let need_w = n
            .checked_mul(k)
            .ok_or_else(|| CublasError::InvalidArgs("n * k overflow".into()))?;
        let need_y = m
            .checked_mul(n)
            .ok_or_else(|| CublasError::InvalidArgs("m * n overflow".into()))?;

        if x.len() < need_x {
            return Err(CublasError::InvalidArgs(format!(
                "x.len()={} < m*k={need_x}",
                x.len()
            )));
        }
        if w.len() < need_w {
            return Err(CublasError::InvalidArgs(format!(
                "w.len()={} < n*k={need_w}",
                w.len()
            )));
        }
        if y.len() < need_y {
            return Err(CublasError::InvalidArgs(format!(
                "y.len()={} < m*n={need_y}",
                y.len()
            )));
        }

        // SAFETY: Buffer lengths and element types were validated above.
        unsafe {
            self.linear_raw::<T>(
                stream,
                x.cu_deviceptr(),
                w.cu_deviceptr(),
                y.cu_deviceptr(),
                m,
                n,
                k,
                alpha,
                beta,
            )
        }
    }

    /// Raw-pointer version of row-major `Y[m, n] = alpha * (X[m, k] @ W[n, k]^T) + beta * Y[m, n]`.
    ///
    /// Useful for `DeviceSlice`s, scratch arenas, and packed weight slabs.
    ///
    /// # Safety
    /// `x_ptr`, `w_ptr`, and `y_ptr` must be valid device pointers on `self.ctx`
    /// with at least `m*k`, `n*k`, and `m*n` elements of `T` respectively, and
    /// `y_ptr` must not alias `x_ptr` or `w_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn linear_raw<T: CublasDtype>(
        &mut self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        y_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), CublasError> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T
        // <=> Col-major Y^T[N, M] = (W^T)^T[N, K] @ X^T[K, M]
        //     with A = W (col [K, N], lda = K, OP_T),
        //          B = X (col [K, M], ldb = K, OP_N),
        //          C = Y (col [N, M], ldc = N).
        unsafe {
            self.gemm_ex_raw(
                stream,
                CublasOp::T,
                CublasOp::N,
                n,
                m,
                k,
                alpha,
                w_ptr,
                T::CUDA_DATA_TYPE,
                k,
                x_ptr,
                T::CUDA_DATA_TYPE,
                k,
                beta,
                y_ptr,
                T::CUDA_DATA_TYPE,
                n,
            )
        }
    }

    /// Direct low-level column-major `cublasGemmEx` call with `CUBLAS_COMPUTE_32F`.
    ///
    /// # Safety
    /// All device pointers, data types, dimensions, and leading dimensions must
    /// satisfy the `cublasGemmEx` contract on `self.ctx`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_ex_raw(
        &mut self,
        stream: &CudaStream,
        trans_a: CublasOp,
        trans_b: CublasOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: u64,
        a_type: c_int,
        lda: usize,
        b_ptr: u64,
        b_type: c_int,
        ldb: usize,
        beta: f32,
        c_ptr: u64,
        c_type: c_int,
        ldc: usize,
    ) -> Result<(), CublasError> {
        self.ctx.bind_to_thread()?;
        self.set_stream(stream)?;

        let m = to_c_int("m", m)?;
        let n = to_c_int("n", n)?;
        let k = to_c_int("k", k)?;
        let lda = to_c_int("lda", lda)?;
        let ldb = to_c_int("ldb", ldb)?;
        let ldc = to_c_int("ldc", ldc)?;

        // SAFETY: Caller guarantees device pointer validity and layout; `alpha`
        // and `beta` are host `f32` scalars as required by `CUBLAS_COMPUTE_32F`.
        let status = unsafe {
            (self.lib.gemm_ex)(
                self.raw,
                trans_a as c_int,
                trans_b as c_int,
                m,
                n,
                k,
                (&alpha as *const f32).cast::<c_void>(),
                a_ptr as *const c_void,
                a_type,
                lda,
                b_ptr as *const c_void,
                b_type,
                ldb,
                (&beta as *const f32).cast::<c_void>(),
                c_ptr as *mut c_void,
                c_type,
                ldc,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check_status(status)
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        // SAFETY: `self.raw` was created by `cublasCreate_v2` and is destroyed once here.
        unsafe {
            let _ = (self.lib.destroy)(self.raw);
        }
    }
}
