//! Direct GPU-to-GPU peer-to-peer (P2P) access and async peer copies via CUDA Driver API.

use std::ffi::{c_int, c_void};
use std::fmt;
use std::sync::{Arc, OnceLock};

use cuda_core::{CudaContext, CudaStream, DriverError};
use libloading::Library;

const CUDA_SUCCESS: c_int = 0;

type CuDevicePtr = u64;
type CuContextRaw = *mut c_void;
type CuStreamRaw = *mut c_void;

type FnCuMemcpyPeerAsync = unsafe extern "C" fn(
    CuDevicePtr,  // dstDevice
    CuContextRaw, // dstContext
    CuDevicePtr,  // srcDevice
    CuContextRaw, // srcContext
    usize,        // ByteCount
    CuStreamRaw,  // hStream
) -> c_int;

type FnCuMemcpyHtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStreamRaw) -> c_int;
type FnCuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStreamRaw) -> c_int;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStreamRaw, *mut c_void, u32) -> c_int;
type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStreamRaw, c_int) -> c_int;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStreamRaw, *mut *mut c_void) -> c_int;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> c_int;
type FnCuGraphDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCuGraphExecDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCuGraphLaunch = unsafe extern "C" fn(*mut c_void, CuStreamRaw) -> c_int;

// CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

struct CudaP2pLib {
    _lib: Library,
    memcpy_peer_async: FnCuMemcpyPeerAsync,
    memcpy_htod_async: FnCuMemcpyHtoDAsync,
    memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    stream_wait_event: FnCuStreamWaitEvent,
    stream_begin_capture: FnCuStreamBeginCapture,
    stream_end_capture: FnCuStreamEndCapture,
    graph_instantiate: FnCuGraphInstantiateWithFlags,
    graph_destroy: FnCuGraphDestroy,
    graph_exec_destroy: FnCuGraphExecDestroy,
    graph_launch: FnCuGraphLaunch,
}

// SAFETY: Static function pointers from `libcuda.so.1` are thread-safe to call.
unsafe impl Send for CudaP2pLib {}
unsafe impl Sync for CudaP2pLib {}

#[derive(Debug)]
pub enum P2pError {
    LibraryLoad(String),
    Driver(DriverError),
    CudaStatus(c_int),
}

impl fmt::Display for P2pError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryLoad(msg) => write!(f, "failed to load libcuda for P2P: {msg}"),
            Self::Driver(err) => write!(f, "CUDA driver error in P2P: {err}"),
            Self::CudaStatus(code) => write!(f, "CUDA driver error CUresult={code}"),
        }
    }
}

impl std::error::Error for P2pError {}

impl From<DriverError> for P2pError {
    fn from(err: DriverError) -> Self {
        Self::Driver(err)
    }
}

impl CudaP2pLib {
    fn load() -> Result<&'static Self, P2pError> {
        static LIB: OnceLock<Result<CudaP2pLib, String>> = OnceLock::new();
        let res = LIB.get_or_init(|| unsafe {
            let lib = Library::new("libcuda.so.1")
                .or_else(|_| Library::new("libcuda.so"))
                .map_err(|e| e.to_string())?;
            let memcpy_peer_async = *lib
                .get::<FnCuMemcpyPeerAsync>(b"cuMemcpyPeerAsync\0")
                .map_err(|e| e.to_string())?;
            let memcpy_htod_async = *lib
                .get::<FnCuMemcpyHtoDAsync>(b"cuMemcpyHtoDAsync_v2\0")
                .map_err(|e| e.to_string())?;
            let memcpy_dtoh_async = *lib
                .get::<FnCuMemcpyDtoHAsync>(b"cuMemcpyDtoHAsync_v2\0")
                .map_err(|e| e.to_string())?;
            let stream_wait_event = *lib
                .get::<FnCuStreamWaitEvent>(b"cuStreamWaitEvent\0")
                .map_err(|e| e.to_string())?;
            let stream_begin_capture = *lib
                .get::<FnCuStreamBeginCapture>(b"cuStreamBeginCapture_v2\0")
                .map_err(|e| e.to_string())?;
            let stream_end_capture = *lib
                .get::<FnCuStreamEndCapture>(b"cuStreamEndCapture\0")
                .map_err(|e| e.to_string())?;
            let graph_instantiate = *lib
                .get::<FnCuGraphInstantiateWithFlags>(b"cuGraphInstantiateWithFlags\0")
                .map_err(|e| e.to_string())?;
            let graph_destroy = *lib
                .get::<FnCuGraphDestroy>(b"cuGraphDestroy\0")
                .map_err(|e| e.to_string())?;
            let graph_exec_destroy = *lib
                .get::<FnCuGraphExecDestroy>(b"cuGraphExecDestroy\0")
                .map_err(|e| e.to_string())?;
            let graph_launch = *lib
                .get::<FnCuGraphLaunch>(b"cuGraphLaunch\0")
                .map_err(|e| e.to_string())?;
            Ok(CudaP2pLib {
                _lib: lib,
                memcpy_peer_async,
                memcpy_htod_async,
                memcpy_dtoh_async,
                stream_wait_event,
                stream_begin_capture,
                stream_end_capture,
                graph_instantiate,
                graph_destroy,
                graph_exec_destroy,
                graph_launch,
            })
        });
        res.as_ref().map_err(|m| P2pError::LibraryLoad(m.clone()))
    }
}

/// Enable bidirectional P2P access between all GPU pairs that support it.
pub fn enable_all_peer_access(contexts: &[Arc<CudaContext>]) -> Result<usize, P2pError> {
    let mut enabled_pairs = 0usize;
    for (i, from) in contexts.iter().enumerate() {
        for (j, to) in contexts.iter().enumerate() {
            if i == j {
                continue;
            }
            if cuda_core::peer::can_access_peer(from, to)? {
                cuda_core::peer::enable_peer_access(from, to)?;
                enabled_pairs += 1;
            }
        }
    }
    Ok(enabled_pairs)
}

/// Enqueues an asynchronous GPU-to-GPU peer copy (`cuMemcpyPeerAsync`) on `stream`.
///
/// # Safety
/// `dst_ptr` must be valid on `dst_ctx` and `src_ptr` must be valid on `src_ctx`
/// for at least `num_bytes`. Both contexts must remain alive until `stream` completes.
pub unsafe fn memcpy_peer_async(
    dst_ptr: u64,
    dst_ctx: &CudaContext,
    src_ptr: u64,
    src_ctx: &CudaContext,
    num_bytes: usize,
    stream: &CudaStream,
) -> Result<(), P2pError> {
    if num_bytes == 0 {
        return Ok(());
    }
    let lib = CudaP2pLib::load()?;
    stream.context().bind_to_thread()?;
    let status = unsafe {
        (lib.memcpy_peer_async)(
            dst_ptr,
            dst_ctx.cu_ctx() as CuContextRaw,
            src_ptr,
            src_ctx.cu_ctx() as CuContextRaw,
            num_bytes,
            stream.cu_stream() as CuStreamRaw,
        )
    };
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(P2pError::CudaStatus(status))
    }
}

/// Copies a host slice `src` into the prefix of `dst_ptr` on `stream` (synchronizing if needed
/// only when `sync_after` is true).
///
/// # Safety
/// `dst_ptr` must be valid on `stream.context()` for at least `std::mem::size_of_val(src)` bytes.
/// If `sync_after` is false, `src` must remain valid until `stream` completes.
pub unsafe fn memcpy_htod_prefix<T>(
    dst_ptr: u64,
    src: &[T],
    stream: &CudaStream,
    sync_after: bool,
) -> Result<(), P2pError> {
    let num_bytes = std::mem::size_of_val(src);
    if num_bytes == 0 {
        return Ok(());
    }
    let lib = CudaP2pLib::load()?;
    stream.context().bind_to_thread()?;
    let status = unsafe {
        (lib.memcpy_htod_async)(
            dst_ptr,
            src.as_ptr().cast::<c_void>(),
            num_bytes,
            stream.cu_stream() as CuStreamRaw,
        )
    };
    if status != CUDA_SUCCESS {
        return Err(P2pError::CudaStatus(status));
    }
    if sync_after {
        stream.synchronize()?;
    }
    Ok(())
}

/// Copies a prefix of `src_ptr` into `dst` on `stream` and synchronizes `stream`.
///
/// # Safety
/// `src_ptr` must be valid on `stream.context()` for at least `std::mem::size_of_val(dst)` bytes.
pub unsafe fn memcpy_dtoh_prefix<T>(
    dst: &mut [T],
    src_ptr: u64,
    stream: &CudaStream,
) -> Result<(), P2pError> {
    unsafe { memcpy_dtoh_async_prefix(dst, src_ptr, stream)?; }
    stream.synchronize()?;
    Ok(())
}

/// # Safety
/// The pinned destination must remain live and untouched, and the device
/// source valid and unchanged until the stream completes the copy.
pub(crate) unsafe fn memcpy_dtoh_async_prefix<T>(
    dst: &mut [T], src_ptr: u64, stream: &CudaStream,
) -> Result<(), P2pError> {
    let num_bytes = std::mem::size_of_val(dst);
    if num_bytes == 0 {
        return Ok(());
    }
    let lib = CudaP2pLib::load()?;
    stream.context().bind_to_thread()?;
    let status = unsafe {
        (lib.memcpy_dtoh_async)(
            dst.as_mut_ptr().cast::<c_void>(),
            src_ptr,
            num_bytes,
            stream.cu_stream() as CuStreamRaw,
        )
    };
    if status != CUDA_SUCCESS {
        return Err(P2pError::CudaStatus(status));
    }
    Ok(())
}

/// Makes `stream` wait on `event`, supporting cross-GPU / cross-context events
/// (which `cuStreamWaitEvent` supports natively in CUDA).
pub fn stream_wait_event_cross_ctx(
    stream: &CudaStream,
    event: &cuda_core::CudaEvent,
) -> Result<(), P2pError> {
    let lib = CudaP2pLib::load()?;
    stream.context().bind_to_thread()?;
    let status = unsafe {
        (lib.stream_wait_event)(
            stream.cu_stream() as CuStreamRaw,
            event.cu_event() as *mut c_void,
            0,
        )
    };
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(P2pError::CudaStatus(status))
    }
}

/// Owned instantiated CUDA Graph executable (`CUgraphExec`).
pub struct CudaGraphExec {
    lib: &'static CudaP2pLib,
    ctx: Arc<CudaContext>,
    raw: *mut c_void,
}

unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), P2pError> {
        stream.context().bind_to_thread()?;
        let status =
            unsafe { (self.lib.graph_launch)(self.raw, stream.cu_stream() as CuStreamRaw) };
        if status == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(P2pError::CudaStatus(status))
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        unsafe {
            let _ = (self.lib.graph_exec_destroy)(self.raw);
        }
    }
}

/// Begins thread-local CUDA stream capture on `stream`.
pub fn stream_begin_capture(stream: &CudaStream) -> Result<(), P2pError> {
    let lib = CudaP2pLib::load()?;
    stream.context().bind_to_thread()?;
    let status = unsafe {
        (lib.stream_begin_capture)(
            stream.cu_stream() as CuStreamRaw,
            CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    };
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(P2pError::CudaStatus(status))
    }
}

/// Ends capture on `stream`, instantiates the graph, and destroys the template `CUgraph`.
pub fn stream_end_capture_instantiate(
    stream: &CudaStream,
    ctx: &Arc<CudaContext>,
) -> Result<CudaGraphExec, P2pError> {
    let lib = CudaP2pLib::load()?;
    stream.context().bind_to_thread()?;
    let mut graph: *mut c_void = std::ptr::null_mut();
    let st = unsafe { (lib.stream_end_capture)(stream.cu_stream() as CuStreamRaw, &mut graph) };
    if st != CUDA_SUCCESS {
        return Err(P2pError::CudaStatus(st));
    }
    let mut exec: *mut c_void = std::ptr::null_mut();
    let st2 = unsafe { (lib.graph_instantiate)(&mut exec, graph, 0) };
    unsafe {
        let _ = (lib.graph_destroy)(graph);
    }
    if st2 != CUDA_SUCCESS {
        return Err(P2pError::CudaStatus(st2));
    }
    Ok(CudaGraphExec {
        lib,
        ctx: Arc::clone(ctx),
        raw: exec,
    })
}
