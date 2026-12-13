//! FFI bindings to our native `nvcc`-compiled Ampere (SM86) CUDA C++ kernels
//! (`libchug_cuda.so`): FlashAttention-2 prefill (`mma.sync.m16n8k16`), GQA-grouped
//! shared-KV decode attention, multi-row 128-bit small-M GEMV (`m=1..8`), and
//! 128-bit vectorized 2-GPU NVLink P2P AllReduce+Residual+RMSNorm.

use std::ffi::{c_float, c_int, c_void};
use std::sync::OnceLock;

use cuda_core::CudaStream;
use libloading::Library;

type FnFlashAttnPrefill = unsafe extern "C" fn(
    stream: *mut c_void,
    q_ptr: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    o_ptr: *mut c_void,
    q_tok_off: c_int,
    q_pos0: c_int,
    q_len: c_int,
    kv_len: c_int,
    seq_id: c_int,
    n_q_local: c_int,
    n_kv_local: c_int,
    max_seq_len: c_int,
    scale: c_float,
) -> c_int;

type FnFlashDecodeGqa = unsafe extern "C" fn(
    stream: *mut c_void,
    q_ptr: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    positions: *const u32,
    seq_ids: *const u32,
    o_ptr: *mut c_void,
    m: c_int,
    n_q_local: c_int,
    n_kv_local: c_int,
    max_seq_len: c_int,
    scale: c_float,
) -> c_int;

type FnBf16GemvSmallM = unsafe extern "C" fn(
    stream: *mut c_void,
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    m: c_int,
    n: c_int,
    k: c_int,
) -> c_int;

type FnP2pAdd2RmsnormVec8 = unsafe extern "C" fn(
    stream: *mut c_void,
    hidden: *mut c_void,
    local_delta: *const c_void,
    peer_delta: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    m: c_int,
    h: c_int,
    eps: c_float,
) -> c_int;

type FnP2pBarrier2Gpu = unsafe extern "C" fn(
    stream: *mut c_void,
    local_flag: *mut c_void,
    peer_flag: *mut c_void,
) -> c_int;

type FnP2pPairSumVec8 = unsafe extern "C" fn(
    stream: *mut c_void,
    local_in: *const c_void,
    peer_in: *const c_void,
    out: *mut c_void,
    n_elems: c_int,
) -> c_int;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct BoundaryArgs {
    pub x: u64,
    pub w: u64,
    pub residual: u64,
    pub partial: u64,
    pub out: u64,
    pub peer_partial: u64,
    pub peer_residual: u64,
    pub peer_out: u64,
    pub arrivals: u64,
    pub m: c_int,
    pub n: c_int,
    pub k: c_int,
}
type BoundaryFn = unsafe extern "C" fn(*mut c_void, BoundaryArgs, c_int) -> c_int;
type NativeAtomics = unsafe extern "C" fn(c_int, c_int) -> c_int;
pub struct ChugCudaLib {
    boundary: BoundaryFn,
    native_atomics: NativeAtomics,
    _lib: Library,
    flash_attn_prefill: FnFlashAttnPrefill,
    flash_decode_gqa: FnFlashDecodeGqa,
    bf16_gemv_small_m: FnBf16GemvSmallM,
    p2p_add2_rmsnorm_vec8: FnP2pAdd2RmsnormVec8,
    p2p_barrier_2gpu: FnP2pBarrier2Gpu,
    p2p_pair_sum_vec8: FnP2pPairSumVec8,
}

unsafe impl Send for ChugCudaLib {}
unsafe impl Sync for ChugCudaLib {}

static CHUG_CUDA_LIB: OnceLock<Result<ChugCudaLib, String>> = OnceLock::new();

impl ChugCudaLib {
    pub(crate) fn native_atomics(&self, device: i32, peer: i32) -> bool {
        unsafe { (self.native_atomics)(device, peer) != 0 }
    }

    // All pointers must remain live on their respective devices through the
    // stage fence. A TP2 pair must use the same grid and arrival array.
    pub(crate) unsafe fn boundary(
        &self,
        stream: &CudaStream,
        args: BoundaryArgs,
        mode: i32,
    ) -> Result<(), String> {
        let rc = unsafe { (self.boundary)(stream.cu_stream() as *mut c_void, args, mode) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("boundary CUDA status {rc}"))
        }
    }

    pub fn load() -> Result<&'static Self, String> {
        let res = CHUG_CUDA_LIB.get_or_init(|| unsafe {
            let lib = Library::new("libchug_cuda.so")
                .map_err(|e| format!("failed to load libchug_cuda.so: {e}"))?;
            Ok(ChugCudaLib {
                boundary: *lib
                    .get::<BoundaryFn>(b"chug_boundary\0")
                    .map_err(|e| e.to_string())?,
                native_atomics: *lib
                    .get::<NativeAtomics>(b"chug_native_atomics\0")
                    .map_err(|e| e.to_string())?,
                flash_attn_prefill: *lib
                    .get::<FnFlashAttnPrefill>(b"chug_flash_attn_prefill_bf16_hd128\0")
                    .map_err(|e| e.to_string())?,
                flash_decode_gqa: *lib
                    .get::<FnFlashDecodeGqa>(b"chug_flash_decode_gqa_bf16_hd128\0")
                    .map_err(|e| e.to_string())?,
                bf16_gemv_small_m: *lib
                    .get::<FnBf16GemvSmallM>(b"chug_bf16_gemv_small_m\0")
                    .map_err(|e| e.to_string())?,
                p2p_add2_rmsnorm_vec8: *lib
                    .get::<FnP2pAdd2RmsnormVec8>(b"chug_p2p_add2_rmsnorm_vec8\0")
                    .map_err(|e| e.to_string())?,
                p2p_barrier_2gpu: *lib
                    .get::<FnP2pBarrier2Gpu>(b"chug_p2p_barrier_2gpu\0")
                    .map_err(|e| e.to_string())?,
                p2p_pair_sum_vec8: *lib
                    .get::<FnP2pPairSumVec8>(b"chug_p2p_pair_sum_vec8\0")
                    .map_err(|e| e.to_string())?,
                _lib: lib,
            })
        });
        res.as_ref().map_err(|e| e.clone())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_prefill_bf16_hd128(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        k_cache: u64,
        v_cache: u64,
        o_ptr: u64,
        q_tok_off: usize,
        q_pos0: u32,
        q_len: usize,
        kv_len: usize,
        seq_id: u32,
        n_q_local: usize,
        n_kv_local: usize,
        max_seq_len: usize,
        scale: f32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.flash_attn_prefill)(
                stream.cu_stream() as *mut c_void,
                q_ptr as *const c_void,
                k_cache as *const c_void,
                v_cache as *const c_void,
                o_ptr as *mut c_void,
                q_tok_off as c_int,
                q_pos0 as c_int,
                q_len as c_int,
                kv_len as c_int,
                seq_id as c_int,
                n_q_local as c_int,
                n_kv_local as c_int,
                max_seq_len as c_int,
                scale,
            )
        };
        if rc != 0 {
            return Err(format!("chug_flash_attn_prefill_bf16_hd128 cudaError={rc}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_decode_gqa_bf16_hd128(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        k_cache: u64,
        v_cache: u64,
        positions: u64,
        seq_ids: u64,
        o_ptr: u64,
        m: usize,
        n_q_local: usize,
        n_kv_local: usize,
        max_seq_len: usize,
        scale: f32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.flash_decode_gqa)(
                stream.cu_stream() as *mut c_void,
                q_ptr as *const c_void,
                k_cache as *const c_void,
                v_cache as *const c_void,
                positions as *const u32,
                seq_ids as *const u32,
                o_ptr as *mut c_void,
                m as c_int,
                n_q_local as c_int,
                n_kv_local as c_int,
                max_seq_len as c_int,
                scale,
            )
        };
        if rc != 0 {
            return Err(format!("chug_flash_decode_gqa_bf16_hd128 cudaError={rc}"));
        }
        Ok(())
    }

    pub unsafe fn bf16_gemv_small_m(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        y_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.bf16_gemv_small_m)(
                stream.cu_stream() as *mut c_void,
                x_ptr as *const c_void,
                w_ptr as *const c_void,
                y_ptr as *mut c_void,
                m as c_int,
                n as c_int,
                k as c_int,
            )
        };
        if rc != 0 {
            return Err(format!("chug_bf16_gemv_small_m cudaError={rc}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_add2_rmsnorm_vec8(
        &self,
        stream: &CudaStream,
        hidden_ptr: u64,
        local_delta_ptr: u64,
        peer_delta_ptr: u64,
        weight_ptr: u64,
        out_ptr: u64,
        m: usize,
        h: usize,
        eps: f32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.p2p_add2_rmsnorm_vec8)(
                stream.cu_stream() as *mut c_void,
                hidden_ptr as *mut c_void,
                local_delta_ptr as *const c_void,
                peer_delta_ptr as *const c_void,
                weight_ptr as *const c_void,
                out_ptr as *mut c_void,
                m as c_int,
                h as c_int,
                eps,
            )
        };
        if rc != 0 {
            return Err(format!("chug_p2p_add2_rmsnorm_vec8 cudaError={rc}"));
        }
        Ok(())
    }

    pub unsafe fn p2p_barrier_2gpu(
        &self,
        stream: &CudaStream,
        local_flag_ptr: u64,
        peer_flag_ptr: u64,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.p2p_barrier_2gpu)(
                stream.cu_stream() as *mut c_void,
                local_flag_ptr as *mut c_void,
                peer_flag_ptr as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(format!("chug_p2p_barrier_2gpu cudaError={rc}"));
        }
        Ok(())
    }

    pub unsafe fn p2p_pair_sum_vec8(
        &self,
        stream: &CudaStream,
        local_in_ptr: u64,
        peer_in_ptr: u64,
        out_ptr: u64,
        n_elems: usize,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.p2p_pair_sum_vec8)(
                stream.cu_stream() as *mut c_void,
                local_in_ptr as *const c_void,
                peer_in_ptr as *const c_void,
                out_ptr as *mut c_void,
                n_elems as c_int,
            )
        };
        if rc != 0 {
            return Err(format!("chug_p2p_pair_sum_vec8 cudaError={rc}"));
        }
        Ok(())
    }
}
