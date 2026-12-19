//! Thin dynamic-loading (`libloading`) FFI wrapper around `libcublasLt.so.13`
//! (with cached startup-autotuned `cublasLtMatmulAlgoGetHeuristic` plans and a
//! 32 MiB Split-K workspace) plus `libcublas.so.13` `cublasGemmStridedBatchedEx`
//! for Tensor Core prefill attention.

use std::collections::HashMap;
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

const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
const CUBLAS_STATUS_SUCCESS: c_int = 0;

// cublasLt.h enums
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Serializable/shareable table of empirically autotuned `cublasLtMatmulAlgo_t` blobs.
pub type AutotunedAlgos = HashMap<(usize, usize, usize, c_int), [u64; 8]>;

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
            Self::LibraryLoad(msg) => write!(f, "failed to load libcublasLt/libcublas: {msg}"),
            Self::Driver(err) => write!(f, "CUDA driver error in cuBLASLt wrapper: {err}"),
            Self::Status(code) => write!(f, "cuBLASLt/cuBLAS error status={code}"),
            Self::InvalidArgs(msg) => write!(f, "invalid cuBLASLt arguments: {msg}"),
        }
    }
}

impl std::error::Error for CublasError {}

impl From<DriverError> for CublasError {
    fn from(err: DriverError) -> Self {
        Self::Driver(err)
    }
}

fn check_status(status: c_int) -> Result<(), CublasError> {
    if status == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(CublasError::Status(status))
    }
}

type CublasLtHandleRaw = *mut c_void;
type CublasLtMatmulDescRaw = *mut c_void;
type CublasLtMatrixLayoutRaw = *mut c_void;
type CublasLtMatmulPrefRaw = *mut c_void;
type CublasHandleRaw = *mut c_void;
type CudaStreamRaw = *mut c_void;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

const _: () = assert!(std::mem::size_of::<CublasLtMatmulAlgo>() == 64);
const _: () = assert!(std::mem::size_of::<CublasLtMatmulHeuristicResult>() == 96);

type FnLtCreate = unsafe extern "C" fn(*mut CublasLtHandleRaw) -> c_int;
type FnLtDestroy = unsafe extern "C" fn(CublasLtHandleRaw) -> c_int;
type FnLtMatmulDescCreate =
    unsafe extern "C" fn(*mut CublasLtMatmulDescRaw, c_int, c_int) -> c_int;
type FnLtMatmulDescDestroy = unsafe extern "C" fn(CublasLtMatmulDescRaw) -> c_int;
type FnLtMatmulDescSetAttr =
    unsafe extern "C" fn(CublasLtMatmulDescRaw, c_int, *const c_void, usize) -> c_int;
type FnLtMatrixLayoutCreate =
    unsafe extern "C" fn(*mut CublasLtMatrixLayoutRaw, c_int, u64, u64, i64) -> c_int;
type FnLtMatrixLayoutDestroy = unsafe extern "C" fn(CublasLtMatrixLayoutRaw) -> c_int;
type FnLtMatmulPrefCreate = unsafe extern "C" fn(*mut CublasLtMatmulPrefRaw) -> c_int;
type FnLtMatmulPrefDestroy = unsafe extern "C" fn(CublasLtMatmulPrefRaw) -> c_int;
type FnLtMatmulPrefSetAttr =
    unsafe extern "C" fn(CublasLtMatmulPrefRaw, c_int, *const c_void, usize) -> c_int;
type FnLtAlgoGetHeuristic = unsafe extern "C" fn(
    CublasLtHandleRaw,
    CublasLtMatmulDescRaw,
    CublasLtMatrixLayoutRaw,
    CublasLtMatrixLayoutRaw,
    CublasLtMatrixLayoutRaw,
    CublasLtMatrixLayoutRaw,
    CublasLtMatmulPrefRaw,
    c_int,
    *mut CublasLtMatmulHeuristicResult,
    *mut c_int,
) -> c_int;
type FnLtMatmul = unsafe extern "C" fn(
    CublasLtHandleRaw,
    CublasLtMatmulDescRaw,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayoutRaw,
    *const c_void,
    CublasLtMatrixLayoutRaw,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayoutRaw,
    *mut c_void,
    CublasLtMatrixLayoutRaw,
    *const CublasLtMatmulAlgo,
    *mut c_void,
    usize,
    CudaStreamRaw,
) -> c_int;

// Classic cuBLAS strided batched GEMM for Tensor Core prefill attention
type FnCublasCreate = unsafe extern "C" fn(*mut CublasHandleRaw) -> c_int;
type FnCublasDestroy = unsafe extern "C" fn(CublasHandleRaw) -> c_int;
type FnCublasSetStream = unsafe extern "C" fn(CublasHandleRaw, CudaStreamRaw) -> c_int;
type FnCublasGemmStridedBatchedEx = unsafe extern "C" fn(
    CublasHandleRaw,
    c_int,         // transa
    c_int,         // transb
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const c_void, // alpha
    *const c_void, // A
    c_int,         // Atype
    c_int,         // lda
    i64,           // strideA
    *const c_void, // B
    c_int,         // Btype
    c_int,         // ldb
    i64,           // strideB
    *const c_void, // beta
    *mut c_void,   // C
    c_int,         // Ctype
    c_int,         // ldc
    i64,           // strideC
    c_int,         // batchCount
    c_int,         // computeType
    c_int,         // algo
) -> c_int;

struct CublasLtLib {
    _lib_lt: Library,
    _lib_blas: Library,
    create: FnLtCreate,
    destroy: FnLtDestroy,
    matmul_desc_create: FnLtMatmulDescCreate,
    matmul_desc_destroy: FnLtMatmulDescDestroy,
    matmul_desc_set_attr: FnLtMatmulDescSetAttr,
    matrix_layout_create: FnLtMatrixLayoutCreate,
    matrix_layout_destroy: FnLtMatrixLayoutDestroy,
    matmul_pref_create: FnLtMatmulPrefCreate,
    matmul_pref_destroy: FnLtMatmulPrefDestroy,
    matmul_pref_set_attr: FnLtMatmulPrefSetAttr,
    algo_get_heuristic: FnLtAlgoGetHeuristic,
    matmul: FnLtMatmul,
    blas_create: FnCublasCreate,
    blas_destroy: FnCublasDestroy,
    blas_set_stream: FnCublasSetStream,
    blas_strided_batched_gemm: FnCublasGemmStridedBatchedEx,
}

unsafe impl Send for CublasLtLib {}
unsafe impl Sync for CublasLtLib {}

impl CublasLtLib {
    fn load() -> Result<&'static Self, CublasError> {
        static LIB: OnceLock<Result<CublasLtLib, String>> = OnceLock::new();
        let res = LIB.get_or_init(|| unsafe {
            let lib_lt = Library::new("libcublasLt.so.13")
                .or_else(|_| Library::new("libcublasLt.so"))
                .map_err(|e| e.to_string())?;
            let lib_blas = Library::new("libcublas.so.13")
                .or_else(|_| Library::new("libcublas.so"))
                .map_err(|e| e.to_string())?;
            Ok(CublasLtLib {
                create: *lib_lt
                    .get::<FnLtCreate>(b"cublasLtCreate\0")
                    .map_err(|e| e.to_string())?,
                destroy: *lib_lt
                    .get::<FnLtDestroy>(b"cublasLtDestroy\0")
                    .map_err(|e| e.to_string())?,
                matmul_desc_create: *lib_lt
                    .get::<FnLtMatmulDescCreate>(b"cublasLtMatmulDescCreate\0")
                    .map_err(|e| e.to_string())?,
                matmul_desc_destroy: *lib_lt
                    .get::<FnLtMatmulDescDestroy>(b"cublasLtMatmulDescDestroy\0")
                    .map_err(|e| e.to_string())?,
                matmul_desc_set_attr: *lib_lt
                    .get::<FnLtMatmulDescSetAttr>(b"cublasLtMatmulDescSetAttribute\0")
                    .map_err(|e| e.to_string())?,
                matrix_layout_create: *lib_lt
                    .get::<FnLtMatrixLayoutCreate>(b"cublasLtMatrixLayoutCreate\0")
                    .map_err(|e| e.to_string())?,
                matrix_layout_destroy: *lib_lt
                    .get::<FnLtMatrixLayoutDestroy>(b"cublasLtMatrixLayoutDestroy\0")
                    .map_err(|e| e.to_string())?,
                matmul_pref_create: *lib_lt
                    .get::<FnLtMatmulPrefCreate>(b"cublasLtMatmulPreferenceCreate\0")
                    .map_err(|e| e.to_string())?,
                matmul_pref_destroy: *lib_lt
                    .get::<FnLtMatmulPrefDestroy>(b"cublasLtMatmulPreferenceDestroy\0")
                    .map_err(|e| e.to_string())?,
                matmul_pref_set_attr: *lib_lt
                    .get::<FnLtMatmulPrefSetAttr>(b"cublasLtMatmulPreferenceSetAttribute\0")
                    .map_err(|e| e.to_string())?,
                algo_get_heuristic: *lib_lt
                    .get::<FnLtAlgoGetHeuristic>(b"cublasLtMatmulAlgoGetHeuristic\0")
                    .map_err(|e| e.to_string())?,
                matmul: *lib_lt
                    .get::<FnLtMatmul>(b"cublasLtMatmul\0")
                    .map_err(|e| e.to_string())?,
                blas_create: *lib_blas
                    .get::<FnCublasCreate>(b"cublasCreate_v2\0")
                    .map_err(|e| e.to_string())?,
                blas_destroy: *lib_blas
                    .get::<FnCublasDestroy>(b"cublasDestroy_v2\0")
                    .map_err(|e| e.to_string())?,
                blas_set_stream: *lib_blas
                    .get::<FnCublasSetStream>(b"cublasSetStream_v2\0")
                    .map_err(|e| e.to_string())?,
                blas_strided_batched_gemm: *lib_blas
                    .get::<FnCublasGemmStridedBatchedEx>(b"cublasGemmStridedBatchedEx\0")
                    .map_err(|e| e.to_string())?,
                _lib_lt: lib_lt,
                _lib_blas: lib_blas,
            })
        });
        res.as_ref()
            .map_err(|msg| CublasError::LibraryLoad(msg.clone()))
    }
}

struct CachedPlan {
    desc: CublasLtMatmulDescRaw,
    layout_a: CublasLtMatrixLayoutRaw,
    layout_b: CublasLtMatrixLayoutRaw,
    layout_c: CublasLtMatrixLayoutRaw,
    algo: CublasLtMatmulAlgo,
    has_algo: bool,
}

pub struct CublasHandle {
    lib: &'static CublasLtLib,
    ctx: Arc<CudaContext>,
    raw: CublasLtHandleRaw,
    pref: CublasLtMatmulPrefRaw,
    blas_raw: CublasHandleRaw,
    last_blas_stream: CudaStreamRaw,
    workspace: DeviceBuffer<u8>,
    autotuned: AutotunedAlgos,
    // Plan identity includes the heuristic policy for the same-load control.
    plans: HashMap<(usize, usize, usize, c_int, bool), CachedPlan>,
    pub(crate) skip_prefill_tuning: bool,
}

unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn new(ctx: &Arc<CudaContext>, autotuned: AutotunedAlgos) -> Result<Self, CublasError> {
        let lib = CublasLtLib::load()?;
        ctx.bind_to_thread()?;

        let mut raw: CublasLtHandleRaw = ptr::null_mut();
        check_status(unsafe { (lib.create)(&mut raw) })?;

        let mut pref: CublasLtMatmulPrefRaw = ptr::null_mut();
        check_status(unsafe { (lib.matmul_pref_create)(&mut pref) })?;
        let ws_bytes = WORKSPACE_BYTES;
        check_status(unsafe {
            (lib.matmul_pref_set_attr)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_bytes as *const usize).cast::<c_void>(),
                std::mem::size_of::<usize>(),
            )
        })?;

        let mut blas_raw: CublasHandleRaw = ptr::null_mut();
        check_status(unsafe { (lib.blas_create)(&mut blas_raw) })?;

        let stream = ctx.default_stream();
        let workspace = DeviceBuffer::<u8>::zeroed(&stream, WORKSPACE_BYTES)?;

        Ok(Self {
            lib,
            ctx: Arc::clone(ctx),
            raw,
            pref,
            blas_raw,
            last_blas_stream: ptr::null_mut(),
            workspace,
            autotuned,
            plans: HashMap::new(),
            skip_prefill_tuning: false,
        })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Runs single-GPU startup autotuning over the top 16 cuBLASLt heuristics for each
    /// `(m, n, k, x_ptr, w_ptr, y_ptr)` candidate. Call once on GPU 0 before starting workers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn autotune_bf16_shapes(
        &self,
        stream: &CudaStream,
        jobs: &[(usize, usize, usize, u64, u64, u64)],
    ) -> Result<AutotunedAlgos, CublasError> {
        self.ctx.bind_to_thread()?;
        let mut results = AutotunedAlgos::new();
        const MAX_HEUR: usize = 16;

        for &(m, n, k, x_ptr, w_ptr, y_ptr) in jobs {
            let dtype = CUDA_R_16BF;
            let key = (m, n, k, dtype);
            if results.contains_key(&key) {
                continue;
            }
            let (desc, layout_a, layout_b, layout_c) = self.create_descs(m, n, k, dtype)?;

            let mut heurs = [CublasLtMatmulHeuristicResult {
                algo: CublasLtMatmulAlgo { data: [0; 8] },
                workspace_size: 0,
                state: 0,
                waves_count: 0.0,
                reserved: [0; 4],
            }; MAX_HEUR];
            let mut returned: c_int = 0;
            let status = unsafe {
                (self.lib.algo_get_heuristic)(
                    self.raw,
                    desc,
                    layout_a,
                    layout_b,
                    layout_c,
                    layout_c,
                    self.pref,
                    MAX_HEUR as c_int,
                    heurs.as_mut_ptr(),
                    &mut returned,
                )
            };

            if status == CUBLAS_STATUS_SUCCESS && returned > 0 {
                let count = (returned as usize).min(MAX_HEUR);
                let alpha: f32 = 1.0;
                let beta: f32 = 0.0;
                let mut best_ns = u128::MAX;
                let mut best_algo: Option<[u64; 8]> = None;

                for h in &heurs[..count] {
                    if h.state != 0 || h.workspace_size > self.workspace.num_bytes() {
                        continue;
                    }
                    let st = unsafe {
                        (self.lib.matmul)(
                            self.raw,
                            desc,
                            (&alpha as *const f32).cast::<c_void>(),
                            w_ptr as *const c_void,
                            layout_a,
                            x_ptr as *const c_void,
                            layout_b,
                            (&beta as *const f32).cast::<c_void>(),
                            y_ptr as *const c_void,
                            layout_c,
                            y_ptr as *mut c_void,
                            layout_c,
                            &h.algo as *const CublasLtMatmulAlgo,
                            self.workspace.cu_deviceptr() as *mut c_void,
                            self.workspace.num_bytes(),
                            stream.cu_stream() as CudaStreamRaw,
                        )
                    };
                    if st != CUBLAS_STATUS_SUCCESS {
                        continue;
                    }
                    let _ = stream.synchronize();

                    let t0 = std::time::Instant::now();
                    let mut ok = true;
                    for _ in 0..5 {
                        let s2 = unsafe {
                            (self.lib.matmul)(
                                self.raw,
                                desc,
                                (&alpha as *const f32).cast::<c_void>(),
                                w_ptr as *const c_void,
                                layout_a,
                                x_ptr as *const c_void,
                                layout_b,
                                (&beta as *const f32).cast::<c_void>(),
                                y_ptr as *const c_void,
                                layout_c,
                                y_ptr as *mut c_void,
                                layout_c,
                                &h.algo as *const CublasLtMatmulAlgo,
                                self.workspace.cu_deviceptr() as *mut c_void,
                                self.workspace.num_bytes(),
                                stream.cu_stream() as CudaStreamRaw,
                            )
                        };
                        if s2 != CUBLAS_STATUS_SUCCESS {
                            ok = false;
                            break;
                        }
                    }
                    let _ = stream.synchronize();
                    if ok {
                        let ns = t0.elapsed().as_nanos();
                        if ns < best_ns {
                            best_ns = ns;
                            best_algo = Some(h.algo.data);
                        }
                    }
                }
                if let Some(a) = best_algo {
                    results.insert(key, a);
                }
            }

            unsafe {
                let _ = (self.lib.matrix_layout_destroy)(layout_a);
                let _ = (self.lib.matrix_layout_destroy)(layout_b);
                let _ = (self.lib.matrix_layout_destroy)(layout_c);
                let _ = (self.lib.matmul_desc_destroy)(desc);
            }
        }
        Ok(results)
    }

    /// Raw-pointer version of row-major `Y[m, n] = alpha * (X[m, k] @ W[n, k]^T) + beta * Y[m, n]`.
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
        self.ctx.bind_to_thread()?;

        let dtype = T::CUDA_DATA_TYPE;
        let skip = m > 512 && self.skip_prefill_tuning;
        let key = (m, n, k, dtype, skip);

        if !self.plans.contains_key(&key) {
            let plan = self.build_plan(m, n, k, dtype, skip)?;
            self.plans.insert(key, plan);
        }
        let plan = self.plans.get(&key).unwrap();

        let algo_ptr = if plan.has_algo {
            &plan.algo as *const CublasLtMatmulAlgo
        } else {
            ptr::null()
        };

        let status = unsafe {
            (self.lib.matmul)(
                self.raw,
                plan.desc,
                (&alpha as *const f32).cast::<c_void>(),
                w_ptr as *const c_void,
                plan.layout_a,
                x_ptr as *const c_void,
                plan.layout_b,
                (&beta as *const f32).cast::<c_void>(),
                y_ptr as *const c_void,
                plan.layout_c,
                y_ptr as *mut c_void,
                plan.layout_c,
                algo_ptr,
                self.workspace.cu_deviceptr() as *mut c_void,
                self.workspace.num_bytes(),
                stream.cu_stream() as CudaStreamRaw,
            )
        };
        check_status(status)
    }

    /// Column-major `cublasGemmStridedBatchedEx` (BF16 inputs/outputs, FP32 accumulate)
    /// for Tensor Core batched prefill attention (`Q @ K^T` and `P @ V`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn strided_batched_gemm_bf16(
        &mut self,
        stream: &CudaStream,
        trans_a: CublasOp,
        trans_b: CublasOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: u64,
        lda: usize,
        stride_a: i64,
        b_ptr: u64,
        ldb: usize,
        stride_b: i64,
        beta: f32,
        c_ptr: u64,
        ldc: usize,
        stride_c: i64,
        batch_count: usize,
    ) -> Result<(), CublasError> {
        if m == 0 || n == 0 || batch_count == 0 {
            return Ok(());
        }
        self.ctx.bind_to_thread()?;
        let raw_stream = stream.cu_stream() as CudaStreamRaw;
        if raw_stream != self.last_blas_stream {
            check_status(unsafe { (self.lib.blas_set_stream)(self.blas_raw, raw_stream) })?;
            self.last_blas_stream = raw_stream;
        }
        let status = unsafe {
            (self.lib.blas_strided_batched_gemm)(
                self.blas_raw,
                trans_a as c_int,
                trans_b as c_int,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha as *const f32).cast::<c_void>(),
                a_ptr as *const c_void,
                CUDA_R_16BF,
                lda as c_int,
                stride_a,
                b_ptr as *const c_void,
                CUDA_R_16BF,
                ldb as c_int,
                stride_b,
                (&beta as *const f32).cast::<c_void>(),
                c_ptr as *mut c_void,
                CUDA_R_16BF,
                ldc as c_int,
                stride_c,
                batch_count as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        check_status(status)
    }

    fn create_descs(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: c_int,
    ) -> Result<
        (
            CublasLtMatmulDescRaw,
            CublasLtMatrixLayoutRaw,
            CublasLtMatrixLayoutRaw,
            CublasLtMatrixLayoutRaw,
        ),
        CublasError,
    > {
        let mut desc: CublasLtMatmulDescRaw = ptr::null_mut();
        check_status(unsafe {
            (self.lib.matmul_desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        })?;
        let trans_a: c_int = CublasOp::T as c_int;
        let trans_b: c_int = CublasOp::N as c_int;
        check_status(unsafe {
            (self.lib.matmul_desc_set_attr)(
                desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&trans_a as *const c_int).cast::<c_void>(),
                std::mem::size_of::<c_int>(),
            )
        })?;
        check_status(unsafe {
            (self.lib.matmul_desc_set_attr)(
                desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                (&trans_b as *const c_int).cast::<c_void>(),
                std::mem::size_of::<c_int>(),
            )
        })?;

        let mut layout_a: CublasLtMatrixLayoutRaw = ptr::null_mut();
        let mut layout_b: CublasLtMatrixLayoutRaw = ptr::null_mut();
        let mut layout_c: CublasLtMatrixLayoutRaw = ptr::null_mut();
        check_status(unsafe {
            (self.lib.matrix_layout_create)(&mut layout_a, dtype, k as u64, n as u64, k as i64)
        })?;
        check_status(unsafe {
            (self.lib.matrix_layout_create)(&mut layout_b, dtype, k as u64, m as u64, k as i64)
        })?;
        check_status(unsafe {
            (self.lib.matrix_layout_create)(&mut layout_c, dtype, n as u64, m as u64, n as i64)
        })?;
        Ok((desc, layout_a, layout_b, layout_c))
    }

    fn build_plan(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: c_int,
        skip: bool,
    ) -> Result<CachedPlan, CublasError> {
        let (desc, layout_a, layout_b, layout_c) = self.create_descs(m, n, k, dtype)?;

        if !skip && let Some(&data) = self.autotuned.get(&(m, n, k, dtype)) {
            return Ok(CachedPlan {
                desc,
                layout_a,
                layout_b,
                layout_c,
                algo: CublasLtMatmulAlgo { data },
                has_algo: true,
            });
        }

        let mut heur = CublasLtMatmulHeuristicResult {
            algo: CublasLtMatmulAlgo { data: [0; 8] },
            workspace_size: 0,
            state: 0,
            waves_count: 0.0,
            reserved: [0; 4],
        };
        let mut returned: c_int = 0;
        let status = unsafe {
            (self.lib.algo_get_heuristic)(
                self.raw,
                desc,
                layout_a,
                layout_b,
                layout_c,
                layout_c,
                self.pref,
                1,
                &mut heur,
                &mut returned,
            )
        };
        let has_algo = status == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == 0;

        Ok(CachedPlan {
            desc,
            layout_a,
            layout_b,
            layout_c,
            algo: heur.algo,
            has_algo,
        })
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        unsafe {
            for (_, p) in self.plans.drain() {
                let _ = (self.lib.matrix_layout_destroy)(p.layout_a);
                let _ = (self.lib.matrix_layout_destroy)(p.layout_b);
                let _ = (self.lib.matrix_layout_destroy)(p.layout_c);
                let _ = (self.lib.matmul_desc_destroy)(p.desc);
            }
            let _ = (self.lib.matmul_pref_destroy)(self.pref);
            let _ = (self.lib.destroy)(self.raw);
            let _ = (self.lib.blas_destroy)(self.blas_raw);
        }
    }
}
