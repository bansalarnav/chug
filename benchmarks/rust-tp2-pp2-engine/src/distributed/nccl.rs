//! Thin dynamic-loading (`libloading`) FFI wrapper around `libnccl.so.2`.
//!
//! Designed for single-process, 1-OS-thread-per-GPU execution:
//! call [`NcclComm::init_all`] once on the main thread, then move one
//! [`NcclComm`] handle into each worker thread.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::ptr;
use std::sync::OnceLock;

use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use libloading::Library;

use crate::dtype::{Bf16, F16, FloatElem};

// nccl.h (`ncclResult_t`)
const NCCL_SUCCESS: c_int = 0;

// nccl.h (`ncclDataType_t`)
pub const NCCL_FLOAT16: c_int = 6;
pub const NCCL_FLOAT32: c_int = 7;
pub const NCCL_BFLOAT16: c_int = 9;

// nccl.h (`ncclRedOp_t`)
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcclRedOp {
    Sum = 0,
    Prod = 1,
    Max = 2,
    Min = 3,
    Avg = 4,
}

/// Element types supported by `NcclComm`.
pub trait NcclDtype: FloatElem {
    const NCCL_DATA_TYPE: c_int;
}

impl NcclDtype for Bf16 {
    const NCCL_DATA_TYPE: c_int = NCCL_BFLOAT16;
}

impl NcclDtype for F16 {
    const NCCL_DATA_TYPE: c_int = NCCL_FLOAT16;
}

impl NcclDtype for f32 {
    const NCCL_DATA_TYPE: c_int = NCCL_FLOAT32;
}

#[derive(Debug)]
pub enum NcclError {
    LibraryLoad(String),
    Driver(DriverError),
    Nccl { code: c_int, message: String },
    InvalidArgs(String),
}

impl fmt::Display for NcclError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryLoad(msg) => write!(f, "failed to load libnccl: {msg}"),
            Self::Driver(err) => write!(f, "CUDA driver error in NCCL wrapper: {err}"),
            Self::Nccl { code, message } => write!(f, "NCCL error ({code}): {message}"),
            Self::InvalidArgs(msg) => write!(f, "invalid NCCL arguments: {msg}"),
        }
    }
}

impl std::error::Error for NcclError {}

impl From<DriverError> for NcclError {
    fn from(err: DriverError) -> Self {
        Self::Driver(err)
    }
}

type NcclCommRaw = *mut c_void;
type CudaStreamRaw = *mut c_void;

type FnNcclCommInitAll = unsafe extern "C" fn(*mut NcclCommRaw, c_int, *const c_int) -> c_int;
type FnNcclCommDestroy = unsafe extern "C" fn(NcclCommRaw) -> c_int;
type FnNcclAllReduce = unsafe extern "C" fn(
    *const c_void, // sendbuff
    *mut c_void,   // recvbuff
    usize,         // count
    c_int,         // datatype
    c_int,         // op
    NcclCommRaw,   // comm
    CudaStreamRaw, // stream
) -> c_int;
type FnNcclSend = unsafe extern "C" fn(
    *const c_void, // sendbuff
    usize,         // count
    c_int,         // datatype
    c_int,         // peer
    NcclCommRaw,   // comm
    CudaStreamRaw, // stream
) -> c_int;
type FnNcclRecv = unsafe extern "C" fn(
    *mut c_void,   // recvbuff
    usize,         // count
    c_int,         // datatype
    c_int,         // peer
    NcclCommRaw,   // comm
    CudaStreamRaw, // stream
) -> c_int;
type FnNcclGroupStart = unsafe extern "C" fn() -> c_int;
type FnNcclGroupEnd = unsafe extern "C" fn() -> c_int;
type FnNcclGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

struct NcclLib {
    _lib: Library,
    comm_init_all: FnNcclCommInitAll,
    comm_destroy: FnNcclCommDestroy,
    all_reduce: FnNcclAllReduce,
    send: FnNcclSend,
    recv: FnNcclRecv,
    group_start: FnNcclGroupStart,
    group_end: FnNcclGroupEnd,
    get_error_string: FnNcclGetErrorString,
}

// SAFETY: Function pointers loaded from a `'static` `Library` are thread-safe to read/call.
unsafe impl Send for NcclLib {}
unsafe impl Sync for NcclLib {}

impl NcclLib {
    fn load() -> Result<&'static Self, NcclError> {
        static LIB: OnceLock<Result<NcclLib, String>> = OnceLock::new();
        let res = LIB.get_or_init(|| {
            // SAFETY: Loading NVIDIA's `libnccl` shared object with standard C ABI symbols.
            unsafe {
                let lib = Library::new("libnccl.so.2")
                    .or_else(|_| Library::new("libnccl.so"))
                    .map_err(|e| e.to_string())?;
                let comm_init_all = *lib
                    .get::<FnNcclCommInitAll>(b"ncclCommInitAll\0")
                    .map_err(|e| e.to_string())?;
                let comm_destroy = *lib
                    .get::<FnNcclCommDestroy>(b"ncclCommDestroy\0")
                    .map_err(|e| e.to_string())?;
                let all_reduce = *lib
                    .get::<FnNcclAllReduce>(b"ncclAllReduce\0")
                    .map_err(|e| e.to_string())?;
                let send = *lib
                    .get::<FnNcclSend>(b"ncclSend\0")
                    .map_err(|e| e.to_string())?;
                let recv = *lib
                    .get::<FnNcclRecv>(b"ncclRecv\0")
                    .map_err(|e| e.to_string())?;
                let group_start = *lib
                    .get::<FnNcclGroupStart>(b"ncclGroupStart\0")
                    .map_err(|e| e.to_string())?;
                let group_end = *lib
                    .get::<FnNcclGroupEnd>(b"ncclGroupEnd\0")
                    .map_err(|e| e.to_string())?;
                let get_error_string = *lib
                    .get::<FnNcclGetErrorString>(b"ncclGetErrorString\0")
                    .map_err(|e| e.to_string())?;
                Ok(NcclLib {
                    _lib: lib,
                    comm_init_all,
                    comm_destroy,
                    all_reduce,
                    send,
                    recv,
                    group_start,
                    group_end,
                    get_error_string,
                })
            }
        });
        res.as_ref().map_err(|msg| NcclError::LibraryLoad(msg.clone()))
    }

    fn check(&self, code: c_int) -> Result<(), NcclError> {
        if code == NCCL_SUCCESS {
            return Ok(());
        }
        // SAFETY: `ncclGetErrorString` returns a static NUL-terminated string.
        let msg = unsafe {
            let ptr = (self.get_error_string)(code);
            if ptr.is_null() {
                "unknown NCCL error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(NcclError::Nccl { code, message: msg })
    }
}

/// Begins a NCCL group call (required when issuing multiple send/recv or
/// multi-communicator ops from a single host thread).
pub fn group_start() -> Result<(), NcclError> {
    let lib = NcclLib::load()?;
    // SAFETY: Standard NCCL group delimiter.
    lib.check(unsafe { (lib.group_start)() })
}

/// Ends a NCCL group call and submits all enqueued operations.
pub fn group_end() -> Result<(), NcclError> {
    let lib = NcclLib::load()?;
    // SAFETY: Standard NCCL group delimiter.
    lib.check(unsafe { (lib.group_end)() })
}

/// Runs `f` inside a `ncclGroupStart` / `ncclGroupEnd` block.
pub fn group<F, R>(f: F) -> Result<R, NcclError>
where
    F: FnOnce() -> Result<R, NcclError>,
{
    group_start()?;
    let result = f();
    let end = group_end();
    match (result, end) {
        (Ok(val), Ok(())) => Ok(val),
        (Err(err), _) => Err(err),
        (Ok(_), Err(err)) => Err(err),
    }
}

/// Single-rank NCCL communicator handle.
///
/// Created in a group via [`NcclComm::init_all`] on the main thread, then moved
/// to its dedicated GPU worker thread (`Send`, not `Sync`).
///
/// Always synchronize the GPU stream using this communicator before dropping it.
pub struct NcclComm {
    lib: &'static NcclLib,
    raw: NcclCommRaw,
    rank: usize,
    world_size: usize,
    device_id: i32,
}

// SAFETY: A `ncclComm_t` created via `ncclCommInitAll` on the main thread is
// designed to be moved to and driven exclusively by its rank's worker thread.
unsafe impl Send for NcclComm {}

impl NcclComm {
    /// Initializes a single-process communicator group over `devices` (e.g. `&[0, 1, 2, 3]`).
    ///
    /// Note: `ncclCommInitAll` changes the calling thread's current CUDA device,
    /// so each worker thread should bind its own `CudaContext` after spawning.
    pub fn init_all(devices: &[i32]) -> Result<Vec<Self>, NcclError> {
        if devices.is_empty() {
            return Err(NcclError::InvalidArgs("devices slice must not be empty".into()));
        }
        let ndev = c_int::try_from(devices.len())
            .map_err(|_| NcclError::InvalidArgs("too many devices".into()))?;

        let lib = NcclLib::load()?;
        let mut raw_comms = vec![ptr::null_mut(); devices.len()];

        // SAFETY: `raw_comms` and `devices` both have length `ndev`.
        lib.check(unsafe {
            (lib.comm_init_all)(raw_comms.as_mut_ptr(), ndev, devices.as_ptr())
        })?;

        let world_size = devices.len();
        Ok(raw_comms
            .into_iter()
            .zip(devices.iter().copied())
            .enumerate()
            .map(|(rank, (raw, device_id))| Self {
                lib,
                raw,
                rank,
                world_size,
                device_id,
            })
            .collect())
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Enqueues an in-place `ncclAllReduce` on `buf` over `stream`.
    pub fn all_reduce_inplace<T: NcclDtype>(
        &mut self,
        buf: &mut DeviceBuffer<T>,
        op: NcclRedOp,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        let ptr = buf.cu_deviceptr();
        // SAFETY: `buf` is valid for `buf.len()` elements of `T`; NCCL supports in-place all-reduce.
        unsafe { self.all_reduce_raw::<T>(ptr, ptr, buf.len(), op, stream) }
    }

    /// Enqueues an out-of-place `ncclAllReduce` from `send` into `recv` over `stream`.
    pub fn all_reduce<T: NcclDtype>(
        &mut self,
        send: &DeviceBuffer<T>,
        recv: &mut DeviceBuffer<T>,
        op: NcclRedOp,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        if send.len() != recv.len() {
            return Err(NcclError::InvalidArgs(format!(
                "all_reduce buffer length mismatch: send={} recv={}",
                send.len(),
                recv.len()
            )));
        }
        // SAFETY: Buffer lengths and element types match.
        unsafe {
            self.all_reduce_raw::<T>(
                send.cu_deviceptr(),
                recv.cu_deviceptr(),
                send.len(),
                op,
                stream,
            )
        }
    }

    /// Raw-pointer `ncclAllReduce`.
    ///
    /// # Safety
    /// `send_ptr` and `recv_ptr` must be valid device pointers on this rank's GPU
    /// with at least `count` elements of `T`, and `stream` must belong to this GPU.
    pub unsafe fn all_reduce_raw<T: NcclDtype>(
        &mut self,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        op: NcclRedOp,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        if count == 0 {
            return Ok(());
        }
        stream.context().bind_to_thread()?;
        // SAFETY: Caller guarantees device pointer validity and matching collective calls across ranks.
        self.lib.check(unsafe {
            (self.lib.all_reduce)(
                send_ptr as *const c_void,
                recv_ptr as *mut c_void,
                count,
                T::NCCL_DATA_TYPE,
                op as c_int,
                self.raw,
                stream.cu_stream() as CudaStreamRaw,
            )
        })
    }

    /// Enqueues a point-to-point `ncclSend` to `peer` rank on `stream`.
    pub fn send<T: NcclDtype>(
        &mut self,
        buf: &DeviceBuffer<T>,
        peer: usize,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        // SAFETY: `buf` is valid for `buf.len()` elements of `T`.
        unsafe { self.send_raw::<T>(buf.cu_deviceptr(), buf.len(), peer, stream) }
    }

    /// Raw-pointer `ncclSend`.
    ///
    /// # Safety
    /// `send_ptr` must be a valid device pointer on this rank's GPU with at least
    /// `count` elements of `T`, and `peer` must call a matching `recv`.
    pub unsafe fn send_raw<T: NcclDtype>(
        &mut self,
        send_ptr: u64,
        count: usize,
        peer: usize,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        if count == 0 {
            return Ok(());
        }
        if peer >= self.world_size {
            return Err(NcclError::InvalidArgs(format!(
                "peer rank {peer} out of range for world_size {}",
                self.world_size
            )));
        }
        stream.context().bind_to_thread()?;
        // SAFETY: Caller guarantees device pointer validity and matching peer recv.
        self.lib.check(unsafe {
            (self.lib.send)(
                send_ptr as *const c_void,
                count,
                T::NCCL_DATA_TYPE,
                peer as c_int,
                self.raw,
                stream.cu_stream() as CudaStreamRaw,
            )
        })
    }

    /// Enqueues a point-to-point `ncclRecv` from `peer` rank on `stream`.
    pub fn recv<T: NcclDtype>(
        &mut self,
        buf: &mut DeviceBuffer<T>,
        peer: usize,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        // SAFETY: `buf` is valid for `buf.len()` elements of `T`.
        unsafe { self.recv_raw::<T>(buf.cu_deviceptr(), buf.len(), peer, stream) }
    }

    /// Raw-pointer `ncclRecv`.
    ///
    /// # Safety
    /// `recv_ptr` must be a valid device pointer on this rank's GPU with at least
    /// `count` elements of `T`, and `peer` must call a matching `send`.
    pub unsafe fn recv_raw<T: NcclDtype>(
        &mut self,
        recv_ptr: u64,
        count: usize,
        peer: usize,
        stream: &CudaStream,
    ) -> Result<(), NcclError> {
        if count == 0 {
            return Ok(());
        }
        if peer >= self.world_size {
            return Err(NcclError::InvalidArgs(format!(
                "peer rank {peer} out of range for world_size {}",
                self.world_size
            )));
        }
        stream.context().bind_to_thread()?;
        // SAFETY: Caller guarantees device pointer validity and matching peer send.
        self.lib.check(unsafe {
            (self.lib.recv)(
                recv_ptr as *mut c_void,
                count,
                T::NCCL_DATA_TYPE,
                peer as c_int,
                self.raw,
                stream.cu_stream() as CudaStreamRaw,
            )
        })
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was initialized by `ncclCommInitAll` and is destroyed once here.
        unsafe {
            let _ = (self.lib.comm_destroy)(self.raw);
        }
    }
}
