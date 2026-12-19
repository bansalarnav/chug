//! FFI bindings to our native `nvcc`-compiled Ampere (SM86) CUDA C++ kernels
//! (`libchug_cuda.so`): FlashAttention-2 prefill (`mma.sync.m16n8k16`), GQA-grouped
//! shared-KV decode attention, multi-row 128-bit small-M GEMV (`m=1..8`), and
//! 128-bit vectorized 2-GPU NVLink P2P AllReduce+Residual+RMSNorm.

use std::ffi::{c_float, c_int, c_void};
use std::sync::OnceLock;

use cuda_core::{CudaStream,CudaEvent};
use libloading::Library;

// One contiguous region in a packed prompt batch. Matches PrefillSpan in CUDA.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct PrefillSpan {
    pub offset: u32,
    pub seq: u32,
    pub position: u32,
    pub length: u32,
}

fn singletons(spans: &[PrefillSpan]) -> usize {
    spans.iter().enumerate().take_while(|(i, span)| {
        span.offset as usize == *i && span.length == 1 && span.position > 0
    }).count()
}

type FnPackedPrefill = unsafe extern "C" fn(
    *mut c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
    *const PrefillSpan, c_int, c_int, c_int, c_int, c_float,
) -> c_int;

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

type FnStagedDecode = unsafe extern "C" fn(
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
    parts: c_int,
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

type FnSlicedAddRmsnormVec8 = unsafe extern "C" fn(
    stream: *mut c_void,
    hidden: *mut c_void,
    sliced_delta: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    m: c_int,
    m_stride: c_int,
    h: c_int,
    h_slice: c_int,
    eps: c_float,
) -> c_int;

type FnSlicedAddInplaceVec8 = unsafe extern "C" fn(
    stream: *mut c_void,
    hidden: *mut c_void,
    sliced_delta: *const c_void,
    m: c_int,
    m_stride: c_int,
    h: c_int,
    h_slice: c_int,
) -> c_int;

type FnSlicedAdd2RmsnormVec8 = unsafe extern "C" fn(
    stream: *mut c_void,
    hidden: *mut c_void,
    sliced_a: *const c_void,
    sliced_b: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    m: c_int,
    m_stride: c_int,
    h: c_int,
    h_slice: c_int,
    eps: c_float,
) -> c_int;

type FnSlicedAdd2InplaceVec8 = unsafe extern "C" fn(
    stream: *mut c_void,
    hidden: *mut c_void,
    sliced_a: *const c_void,
    sliced_b: *const c_void,
    m: c_int,
    m_stride: c_int,
    h: c_int,
    h_slice: c_int,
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
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Tp4Reduce {
    pub local: u64,
    pub sibling: u64,
    pub partial: u64,
    pub incoming: u64,
    pub remote: u64,
    pub flags: u64,
    pub sibling_flag: u64,
    pub remote_flag: u64,
    pub rank: c_int,
    pub elements: c_int,
    pub use_dma: c_int,
}
/// A stream dedicated to transmitting completed pieces of a TP4 sum.
/// Both dependencies are recorded and consumed on the GPU. Allocate one
/// reusable pair of events per worker, before the first graph capture.
pub(crate) struct CopyPipe {
    stream: std::sync::Arc<CudaStream>,
    ready: CudaEvent,
    received: CudaEvent,
}

impl CopyPipe {
    pub(crate) fn new(work: &CudaStream) -> Result<Self,String> {
        Ok(Self {
            stream: work.context().new_stream().map_err(|e|e.to_string())?,
            ready: work.record_event(None).map_err(|e|e.to_string())?,
            received: work.record_event(None).map_err(|e|e.to_string())?,
        })
    }
}

fn reduction_stripes(bytes:usize) -> (i32,bool) {
    // Use a single copy for small messages. Overlap only scatter at
    // intermediate sizes to avoid an extra cross-pair synchronization.
    const MIB: usize = 1<<20;
    if bytes < MIB/4 { (1,false) }
    else if bytes < MIB { (2,false) }
    else if bytes < 2*MIB { (2,true) }
    else { (4,true) }
}

type Tp4PipelineFn = unsafe extern "C" fn(
    *mut c_void,*mut c_void,*mut c_void,*mut c_void,Tp4Reduce,c_int,bool,
) -> c_int;
type MergeVocabFn = unsafe extern "C" fn(
    *mut c_void, *mut f32, *mut u32, *const f32, *const u32, u32,
) -> c_int;
type Tp4PairsFn = unsafe extern "C" fn(*mut c_void, Tp4Reduce, *mut c_void, c_int) -> c_int;
type Tp4ReduceFn = unsafe extern "C" fn(*mut c_void, Tp4Reduce) -> c_int;
type BoundaryFn = unsafe extern "C" fn(*mut c_void, BoundaryArgs, c_int) -> c_int;
type NativeAtomics = unsafe extern "C" fn(c_int, c_int) -> c_int;
pub struct ChugCudaLib {
    tp4_reduce: Tp4ReduceFn,
    tp4_pipeline: Tp4PipelineFn,
    tp4_pairs: Tp4PairsFn,
    merge_vocab: MergeVocabFn,
    boundary: BoundaryFn,
    native_atomics: NativeAtomics,
    _lib: Library,
    packed_prefill: FnPackedPrefill,
    flash_attn_prefill: FnFlashAttnPrefill,
    flash_decode_gqa: FnFlashDecodeGqa,
    staged_decode: FnStagedDecode,
    bf16_gemv_small_m: FnBf16GemvSmallM,
    p2p_add2_rmsnorm_vec8: FnP2pAdd2RmsnormVec8,
    p2p_barrier_2gpu: FnP2pBarrier2Gpu,
    p2p_pair_sum_vec8: FnP2pPairSumVec8,
    sliced_add_rmsnorm_vec8: FnSlicedAddRmsnormVec8,
    sliced_add_inplace_vec8: FnSlicedAddInplaceVec8,
    sliced_add2_rmsnorm_vec8: FnSlicedAdd2RmsnormVec8,
    sliced_add2_inplace_vec8: FnSlicedAdd2InplaceVec8,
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

    // Both remote arrays must be readable from the local GPU until the
    // merge has completed. All four arrays must contain at least count rows.
    pub(crate) unsafe fn merge_vocab(
        &self, stream: &CudaStream, scores: u64, ids: u64,
        peer_scores: u64, peer_ids: u64, count: usize,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.merge_vocab)(
                stream.cu_stream() as *mut c_void,
                scores as *mut f32,
                ids as *mut u32,
                peer_scores as *const f32,
                peer_ids as *const u32,
                count as u32,
            )
        };
        if rc != 0 { return Err(format!("chug_merge_vocab cudaError={rc}")); }
        Ok(())
    }

    pub(crate) unsafe fn tp4_pairs(
        &self,stream:&CudaStream,args:Tp4Reduce,near:u64,mode:u8,
    ) -> Result<(),String> {
        let rc=unsafe { (self.tp4_pairs)(
            stream.cu_stream() as *mut c_void, args, near as *mut c_void, mode as c_int
        ) };
        if rc != 0 {return Err(format!("chug_tp4_pairs cudaError={rc}"));}
        Ok(())
    }

    pub(crate) unsafe fn tp4_reduce(&self, stream: &CudaStream, args: Tp4Reduce, pipe:Option<&CopyPipe>) -> Result<(), String> {
        let work = stream.cu_stream() as *mut c_void;
        // Each GPU sends one half of the BF16 tensor, i.e. elements bytes.
        let (stripes,early) = reduction_stripes(args.elements as usize);
        let rc = if args.use_dma==2 && stripes>1 {
            let pipe=pipe.ok_or("missing TP4 copy stream")?;
            unsafe {
                (self.tp4_pipeline)(work,pipe.stream.cu_stream() as *mut c_void,
                    pipe.ready.cu_event() as *mut c_void,pipe.received.cu_event() as *mut c_void,
                    args,stripes,early)
            }
        } else {
            unsafe { (self.tp4_reduce)(work, args) }
        };
        if rc != 0 {
            return Err(format!("chug_tp4_reduce cudaError={rc}"));
        }
        Ok(())
    }

    pub fn load() -> Result<&'static Self, String> {
        let res = CHUG_CUDA_LIB.get_or_init(|| unsafe {
            let lib = Library::new("libchug_cuda.so")
                .map_err(|e| format!("failed to load libchug_cuda.so: {e}"))?;
            Ok(ChugCudaLib {
                merge_vocab: *lib
                    .get::<MergeVocabFn>(b"chug_merge_vocab\0")
                    .map_err(|e| e.to_string())?,
                tp4_pairs: *lib
                    .get::<Tp4PairsFn>(b"chug_tp4_pairs\0")
                    .map_err(|e| e.to_string())?,
                tp4_pipeline: *lib
                    .get::<Tp4PipelineFn>(b"chug_tp4_pipeline\0")
                    .map_err(|e| e.to_string())?,
                tp4_reduce: *lib
                    .get::<Tp4ReduceFn>(b"chug_tp4_reduce\0")
                    .map_err(|e| e.to_string())?,
                boundary: *lib
                    .get::<BoundaryFn>(b"chug_boundary\0")
                    .map_err(|e| e.to_string())?,
                native_atomics: *lib
                    .get::<NativeAtomics>(b"chug_native_atomics\0")
                    .map_err(|e| e.to_string())?,
                packed_prefill: *lib
                    .get::<FnPackedPrefill>(b"chug_packed_prefill\0")
                    .map_err(|e| e.to_string())?,
                flash_attn_prefill: *lib
                    .get::<FnFlashAttnPrefill>(b"chug_flash_attn_prefill_bf16_hd128\0")
                    .map_err(|e| e.to_string())?,
                staged_decode: *lib
                    .get::<FnStagedDecode>(b"chug_staged_decode\0")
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
                sliced_add_rmsnorm_vec8: *lib
                    .get::<FnSlicedAddRmsnormVec8>(b"chug_sliced_add_rmsnorm_vec8\0")
                    .map_err(|e| e.to_string())?,
                sliced_add_inplace_vec8: *lib
                    .get::<FnSlicedAddInplaceVec8>(b"chug_sliced_add_inplace_vec8\0")
                    .map_err(|e| e.to_string())?,
                sliced_add2_rmsnorm_vec8: *lib
                    .get::<FnSlicedAdd2RmsnormVec8>(b"chug_sliced_add2_rmsnorm_vec8\0")
                    .map_err(|e| e.to_string())?,
                sliced_add2_inplace_vec8: *lib
                    .get::<FnSlicedAdd2InplaceVec8>(b"chug_sliced_add2_inplace_vec8\0")
                    .map_err(|e| e.to_string())?,
                _lib: lib,
            })
        });
        res.as_ref().map_err(|e| e.clone())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn packed_prefill(
        &self, stream: &CudaStream, q: u64, k: u64, v: u64, o: u64, spans: &[PrefillSpan],
        positions: u64, seq: u64, hybrid: bool, parts: u8,
        heads: usize, kv_heads: usize, max_len: usize, scale: f32,
    ) -> Result<(), String> {
        // Live admission puts one-token continuations at the front. They
        // share GEMMs with the prompts, but a 64-row attention tile per
        // continuation is wasteful. Keep all later span offsets absolute.
        let prefix = if hybrid {
            singletons(spans)
        } else { 0 };
        if prefix != 0 {
            unsafe {
                self.flash_decode_gqa_bf16_hd128(
                    stream, q, k, v, positions, seq, o, prefix, heads, kv_heads, max_len, scale, parts,
                )?;
            }
        }
        let spans = &spans[prefix..];
        if spans.is_empty() { return Ok(()); }
        let rc = unsafe {
            (self.packed_prefill)(
                stream.cu_stream() as *mut c_void,
                q as *const c_void, k as *const c_void, v as *const c_void, o as *mut c_void,
                spans.as_ptr(), spans.len() as c_int, heads as c_int,
                kv_heads as c_int, max_len as c_int, scale,
            )
        };
        if rc != 0 {
            return Err(format!("chug_packed_prefill cudaError={rc}"));
        }
        Ok(())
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
        parts: u8,
    ) -> Result<(), String> {
        let rc = unsafe {
            if parts > 0 && matches!(n_q_local / n_kv_local, 4 | 8) {
                (self.staged_decode)(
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
                    parts as c_int,
                )
            } else {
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
            }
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

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sliced_add_rmsnorm_vec8(
        &self,
        stream: &CudaStream,
        hidden_ptr: u64,
        sliced_delta_ptr: u64,
        weight_ptr: u64,
        out_ptr: u64,
        m: usize,
        m_stride: usize,
        h: usize,
        h_slice: usize,
        eps: f32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.sliced_add_rmsnorm_vec8)(
                stream.cu_stream() as *mut c_void,
                hidden_ptr as *mut c_void,
                sliced_delta_ptr as *const c_void,
                weight_ptr as *const c_void,
                out_ptr as *mut c_void,
                m as c_int,
                m_stride as c_int,
                h as c_int,
                h_slice as c_int,
                eps,
            )
        };
        if rc != 0 {
            return Err(format!("chug_sliced_add_rmsnorm_vec8 cudaError={rc}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sliced_add_inplace_vec8(
        &self,
        stream: &CudaStream,
        hidden_ptr: u64,
        sliced_delta_ptr: u64,
        m: usize,
        m_stride: usize,
        h: usize,
        h_slice: usize,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.sliced_add_inplace_vec8)(
                stream.cu_stream() as *mut c_void,
                hidden_ptr as *mut c_void,
                sliced_delta_ptr as *const c_void,
                m as c_int,
                m_stride as c_int,
                h as c_int,
                h_slice as c_int,
            )
        };
        if rc != 0 {
            return Err(format!("chug_sliced_add_inplace_vec8 cudaError={rc}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sliced_add2_rmsnorm_vec8(
        &self,
        stream: &CudaStream,
        hidden_ptr: u64,
        sliced_a_ptr: u64,
        sliced_b_ptr: u64,
        weight_ptr: u64,
        out_ptr: u64,
        m: usize,
        m_stride: usize,
        h: usize,
        h_slice: usize,
        eps: f32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.sliced_add2_rmsnorm_vec8)(
                stream.cu_stream() as *mut c_void,
                hidden_ptr as *mut c_void,
                sliced_a_ptr as *const c_void,
                sliced_b_ptr as *const c_void,
                weight_ptr as *const c_void,
                out_ptr as *mut c_void,
                m as c_int,
                m_stride as c_int,
                h as c_int,
                h_slice as c_int,
                eps,
            )
        };
        if rc != 0 {
            return Err(format!("chug_sliced_add2_rmsnorm_vec8 cudaError={rc}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sliced_add2_inplace_vec8(
        &self,
        stream: &CudaStream,
        hidden_ptr: u64,
        sliced_a_ptr: u64,
        sliced_b_ptr: u64,
        m: usize,
        m_stride: usize,
        h: usize,
        h_slice: usize,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.sliced_add2_inplace_vec8)(
                stream.cu_stream() as *mut c_void,
                hidden_ptr as *mut c_void,
                sliced_a_ptr as *const c_void,
                sliced_b_ptr as *const c_void,
                m as c_int,
                m_stride as c_int,
                h as c_int,
                h_slice as c_int,
            )
        };
        if rc != 0 {
            return Err(format!("chug_sliced_add2_inplace_vec8 cudaError={rc}"));
        }
        Ok(())
    }
}

// Optional SM86 CUTLASS library. Plans are immutable for the lifetime of
// captured CUDA graphs. Both TP ranks use the same exact-shape lookup.
type Project = unsafe extern "C" fn(*mut c_void, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
pub(crate) struct Cutlass {
    _lib: Library,
    project: Project,
    plans: std::collections::HashMap<(usize, usize, usize), i32>,
}
impl Cutlass {
    pub fn load() -> Result<&'static Self, String> {
        static LIB: OnceLock<Result<Cutlass, String>> = OnceLock::new();
        LIB.get_or_init(|| {
            let path = std::env::var("CHUG_CUTLASS_PLAN").map_err(|_| "set CHUG_CUTLASS_PLAN")?;
            let mut plans = std::collections::HashMap::new();
            for line in std::fs::read_to_string(path)
                .map_err(|e| e.to_string())?
                .lines()
            {
                let cols = line
                    .split_whitespace()
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                let [m, n, k, id] = cols[..] else {
                    return Err("expected m n k id".into());
                };
                if id >= 200 || plans.insert((m, n, k), id as i32).is_some() {
                    return Err("invalid CUTLASS plan".into());
                }
            }
            unsafe {
                let lib = Library::new("libtp_cutlass.so").map_err(|e| e.to_string())?;
                let project = *lib
                    .get::<Project>(b"tp_project\0")
                    .map_err(|e| e.to_string())?;
                Ok(Self {
                    _lib: lib,
                    project,
                    plans,
                })
            }
        })
        .as_ref()
        .map_err(Clone::clone)
    }
    pub fn plan(&self, m: usize, n: usize, k: usize) -> Option<i32> {
        self.plans.get(&(m, n, k)).copied()
    }
    pub unsafe fn run(
        &self,
        stream: &CudaStream,
        args: BoundaryArgs,
        remote: u64,
        id: i32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.project)(
                stream.cu_stream() as *mut c_void,
                args.x,
                args.w,
                args.partial,
                remote,
                args.m,
                args.n,
                args.k,
                id,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("CUTLASS {id} failed with {rc}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuations_are_an_unbroken_prefix() {
        let span = |offset,position,length| PrefillSpan {offset,seq:3,position,length};
        let a=span(0,112,1);
        let b=span(1,88,1);
        let c=span(2,0,20);
        assert_eq!(singletons(&[]),0);
        assert_eq!(singletons(&[a,b]),2);
        assert_eq!(singletons(&[a,b,c]),2);
        assert_eq!(singletons(&[b,c]),0);
        assert_eq!(singletons(&[a,span(1,0,1)]),1);
        assert_eq!(singletons(&[a,span(1,12,3),span(4,55,1)]),1);
    }
}
