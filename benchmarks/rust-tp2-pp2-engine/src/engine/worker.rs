//! Per-GPU synchronous inference worker.
//!
//! Each GPU owns a dedicated OS thread holding its `CudaContext`, `CudaStream`,
//! `CublasHandle`, `NcclComm` (for its TP group), `StageWeights`, `StageKvCache`,
//! `ScratchBuffers`, and P2P peer destination pointers for the next PP stage.

mod head;
mod interleave;
mod policy;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use cuda_core::{CudaContext, CudaEvent, CudaStream, LaunchConfig1D, LaunchConfig2D};

use crate::distributed::nccl::{NcclComm, NcclRedOp};
use crate::distributed::p2p::{
    CudaGraphExec, memcpy_dtoh_prefix, memcpy_htod_prefix, memcpy_peer_async, stream_begin_capture,
    stream_end_capture_instantiate, stream_wait_event_cross_ctx,
};
use crate::distributed::topology::WorkerPlacement;
use crate::dtype::Bf16;
use crate::kernels::cuda_ffi::{ChugCudaLib, PrefillSpan};
use crate::kernels::fused;
use crate::model::config::ModelConfig;
use crate::model::weights::StageWeights;
use crate::runtime::cublas::{AutotunedAlgos, CublasHandle};
use crate::runtime::kv_cache::{ScratchBuffers, StageKvCache};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, serde::Serialize, serde::Deserialize)]
pub enum Boundary {
    Dma,
    Push,
    Local,
    Stream,
    LayerLocal,
    LayerStream,
    CutLocal,
    CutPeer,
    CutDecode,
    CutLocalDecode,
    CutAuto,
}
impl Boundary {
    pub(crate) fn cut(self) -> bool {
        matches!(
            self,
            Self::CutLocal | Self::CutPeer | Self::CutDecode | Self::CutLocalDecode | Self::CutAuto
        )
    }
    pub(crate) fn layer(self) -> bool {
        self.cut() || matches!(self, Self::LayerLocal | Self::LayerStream)
    }
}

/// Selected once per burst. Keep algorithm choices in the graph identity so
/// switching back and forth cannot silently replay a different implementation.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug, Hash, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct KernelPlan {
    pub packed: bool,
    pub warp_rope: bool,
    pub skip_prefill_tuning: bool,
    pub hybrid: bool,
    pub fill_chunks: bool,
    pub prefetch_kv: bool,
    pub split_kv: bool,
    pub split_head: bool,
    pub host_embed: bool,
    pub decode_parts: u8,
    pub tree4: bool,
    pub small_pair: u8,
    pub tree_dma: bool,
    pub tree_copy: bool,
    pub tree_stream: bool,
    pub graph4: bool,
    pub groups: u8,
    /// Optional independent threshold for interleaving two decode groups.
    pub dual_from: usize,
    pub serial: bool,
    pub prefill_only: bool,
    pub pair_chunks: bool,
    /// Logical boundary between existing prompt chunks. Never used in decode.
    pub(crate) split: usize,
}

impl KernelPlan {
    pub fn parse(value: &str) -> Result<Self, String> {
        let mut plan = Self::default();
        for item in value.split('+') {
            match item {
                "base" | "dma" => (),
                "packed" => plan.packed = true,
                "warp-rope" => plan.warp_rope = true,
                "old-plans" => plan.skip_prefill_tuning = true,
                "hybrid" => {
                    plan.packed = true;
                    plan.hybrid = true;
                }
                "fill" => plan.fill_chunks = true,
                "prefetch" => plan.prefetch_kv = true,
                "split-kv" => {
                    plan.split_kv = true;
                    plan.prefetch_kv = true;
                }
                "split-head" => plan.split_head = true,
                "host-embed" => plan.host_embed = true,
                "staged" if plan.decode_parts==0 => plan.decode_parts = 1,
                "ordered2" if plan.decode_parts==0 => plan.decode_parts = 2,
                "striped" if plan.decode_parts==0 => plan.decode_parts = 4,
                "ordered4" if plan.decode_parts==0 => plan.decode_parts = 8,
                "tree4" | "tree4-eager" | "tree4-ce" | "tree4-copy" | "tree4-stream" if !plan.tree4 => {
                    plan.tree4 = true;
                    plan.tree_stream = item == "tree4-stream";
                    plan.tree_dma = item == "tree4-ce" || plan.tree_stream;
                    plan.tree_copy = item == "tree4-copy";
                    plan.graph4 |= matches!(item, "tree4" | "tree4-ce" | "tree4-stream");
                }
                "signal4" if plan.small_pair == 0 => plan.small_pair = 1,
                "push4" if plan.small_pair == 0 => plan.small_pair = 2,
                "split-push4" if plan.small_pair == 0 => plan.small_pair = 3,
                "graph4" => plan.graph4 = true,
                _ if item.starts_with("dual=") && plan.dual_from == 0 => {
                    plan.dual_from = item[5..].parse::<usize>().ok()
                        .filter(|n| *n >= 64)
                        .ok_or("dual= expects a minimum of 64 decode rows")?;
                }
                "paired" | "paired-serial" if plan.groups == 0 => {
                    plan.groups = 2;
                    plan.prefill_only = true;
                    plan.serial = item == "paired-serial";
                    plan.pair_chunks = true;
                }
                _ => {
                    let mut options = ["interleave", "serial", "prompt"].into_iter();
                    let prefix = options.find(|p| item.starts_with(p) && plan.groups == 0)
                        .ok_or_else(|| format!("unknown or incompatible CHUG_KERNELS option {item}"))?;
                    plan.serial = prefix == "serial";
                    plan.prefill_only = prefix == "prompt";
                    plan.groups = item[prefix.len()..].parse::<u8>()
                        .ok().filter(|n| (2..=8).contains(n))
                        .ok_or("expected 2..8 interleaved groups")?;
                }
            }
        }
        if plan.dual_from != 0 && plan.groups != 0 && !plan.prefill_only {
            return Err("dual= cannot be combined with another decode schedule".into());
        }
        if plan.tree_copy && plan.graph4 {
            return Err("tree4-copy exchanges events between ranks and requires eager execution".into());
        }
        Ok(plan)
    }

    pub(crate) fn requires_unsliced(self) -> bool {
        self.tree4 || self.small_pair != 0 || self.graph4 || self.groups > 0 || self.dual_from > 0
    }

    /// TP2 uses local copies on the prefill path. Its decode graphs
    /// continue to use the existing direct, fused peer reads.
    pub(crate) fn tp2_prompt(self) -> bool {
        self.groups >= 2 && self.prefill_only && !self.tree4 && self.small_pair == 0
            && !self.graph4 && self.dual_from == 0
    }

    /// On the two-process TP2+PP2 route, only local attention and chunk
    /// selection can be changed. No TP4, helper, or split storage is present.
    pub(crate) fn valid_for_link(self) -> bool {
        !self.requires_unsliced()
            && !self.tree_dma && !self.tree_copy && !self.tree_stream
            && !self.split_head && !self.pair_chunks && self.split == 0
            && matches!(self.decode_parts, 0 | 1 | 2 | 4 | 8)
    }

    /// Only combine eligible prompt spans. Decode uses its own row budget,
    /// which lets the caller amortize a second read of the model weights.
    fn lanes(self, rows: usize, decode: bool) -> Option<(usize, usize)> {
        let groups = if decode && self.dual_from > 0 {
            if rows < self.dual_from { return None; }
            2
        } else {
            if decode && self.prefill_only { return None; }
            self.groups as usize
        };
        if !(2..=8).contains(&groups) || rows < groups * 32 {
            return None;
        }
        let width = if !decode && self.pair_chunks {
            self.split
        } else {
            rows.div_ceil(groups).next_multiple_of(8)
        };
        if width < 32 || width > (rows - 32)/(groups - 1) {
            return None;
        }
        Some((groups,width))
    }
}

type GraphKey = (usize, usize, usize, bool, Boundary, KernelPlan);

/// A single microbatch work unit flowing through the pipeline.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MicrobatchMeta {
    pub slot: usize,
    pub step_id: usize,
    pub n_tokens: usize,
    /// Only populated on stage 0 (input token IDs).
    pub token_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub seq_ids: Vec<u32>,
    /// Indices into `0..n_tokens` for which the last stage should compute logits + argmax.
    /// Empty for intermediate prefill chunks.
    pub sample_indices: Vec<u32>,
    /// True if `sample_indices == 0..n_tokens` (decode fast path: skip gather_rows).
    pub sample_all_sequential: bool,
    pub overlap: bool,
    pub ring: bool,
    pub boundary: Boundary,
    #[serde(default)]
    pub plan: KernelPlan,
    /// Virtual pipeline stage index (`0..placement.v_stages()`). Always `0` for standard `V=1` PP.
    #[serde(default)]
    pub v_stage: usize,
}

/// Message passed from stage `s` to stage `s+1` for the same `tp_rank`.
pub struct StageHandoff {
    pub meta: MicrobatchMeta,
    /// GPU event recorded on stage `s`'s stream right after `cuMemcpyPeerAsync` into
    /// stage `s+1`'s `hidden_slots[meta.slot]`.
    pub ready_event: CudaEvent,
    pub(crate) tiles: Vec<CudaEvent>,
}

/// Message from a worker to the coordinator (or previous stage).
#[derive(serde::Serialize, serde::Deserialize)]
pub enum WorkerOutput {
    /// Sent by each TP rank of the last stage when `sample_indices` is non-empty.
    Sampled {
        slot: usize,
        step_id: usize,
        tp_rank: usize,
        vals: Vec<f32>,
        ids: Vec<u32>,
    },
    /// Sent by each TP rank of the last stage when a non-sampling prefill chunk completes.
    ChunkDone {
        slot: usize,
        step_id: usize,
        tp_rank: usize,
    },
    /// Fatal worker error.
    Error(String),
}

pub enum WorkerCommand {
    /// Stage 0 receives microbatches directly from the coordinator (`v_stage = 0`).
    RunMicrobatch(MicrobatchMeta),
    /// Stage 0 receives looped-back microbatches from the last physical stage (`v_stage > 0`).
    RunHandoff(StageHandoff),
    /// Shutdown cleanly.
    Shutdown,
}

#[derive(Clone)]
pub enum HandoffSender {
    Stage(Sender<StageHandoff>),
    Loopback(Sender<WorkerCommand>),
}

impl HandoffSender {
    pub fn send(&self, handoff: StageHandoff) -> Result<(), String> {
        match self {
            Self::Stage(tx) => tx
                .send(handoff)
                .map_err(|_| "next stage handoff channel closed".to_string()),
            Self::Loopback(tx) => tx
                .send(WorkerCommand::RunHandoff(handoff))
                .map_err(|_| "stage 0 loopback channel closed".to_string()),
        }
    }
}

/// Peer destination info for handing off hidden states to stage `(pp_rank + 1) % pp_size`.
#[derive(Clone)]
pub struct NextStagePeer {
    pub sibling: Option<(Vec<u64>, Vec<u64>)>,
    pub ctx: Arc<CudaContext>,
    pub hidden_slot_ptrs: Vec<u64>,
    pub handoff_tx: HandoffSender,
}

/// Direct NVLink/P2P peer pointers for fused 2-GPU TP all-reduce + residual + RMSNorm.
#[derive(Clone)]
pub struct Tp2Peer {
    pub context: Arc<CudaContext>,
    pub mirror: [u64; 2],
    pub proj_out_ptrs: [u64; 2],
    pub embed_ptr: u64,
    pub flag_ptr: u64,
}

/// Hierarchical 2-level NVLink->PCIe P2P/DMA peer pointers for 4-GPU TP all-reduce + residual + RMSNorm.
#[derive(Clone)]
pub struct Tp4Peer {
    pub nvlink_proj_out_ptrs: [u64; 2],
    pub nvlink_recv_ptrs: [u64; 2],
    pub nvlink_ctx: Arc<CudaContext>,
    pub nvlink_embed_ptr: u64,
    pub nvlink_flag_ptr: u64,
    pub pcie_pair_sum_ptrs: [u64; 2],
    pub pcie_recv_ptrs: [u64; 2],
    pub pcie_flag_ptr: u64,
    pub pcie_ctx: Arc<CudaContext>,
}

/// Held alive per slot so async H2D copies never read freed host memory.
#[derive(Default)]
struct SlotHostMeta {
    embedding: Option<cuda_core::PinnedHostBuffer<Bf16>>,
    token_ids: Vec<u32>,
    positions: Vec<u32>,
    seq_ids: Vec<u32>,
    sample_indices: Vec<u32>,
}

// Keep timing events off the hot path unless explicitly requested. Read them
// only after draining both streams so tracing never serializes the pipeline.
#[derive(Default)]
struct PipelineTrace {
    events: Vec<(usize, usize, &'static str, CudaEvent)>,
}

impl PipelineTrace {
    fn mark(
        &mut self,
        stream: &CudaStream,
        step: usize,
        rows: usize,
        label: &'static str,
    ) -> Result<(), String> {
        if self.events.len() < 2048 {
            let event = stream
                .record_event(Some(0))
                .map_err(|e| format!("trace {label}: {e}"))?;
            self.events.push((step, rows, label, event));
        }
        Ok(())
    }

    fn report(&self, gpu: usize, shared_origin: Option<&CudaEvent>, stream: &CudaStream) {
        if let Some(origin) = shared_origin {
            let lane = stream.cu_stream() as usize;
            for (step, rows, label, event) in &self.events {
                if let Ok(ms) = origin.elapsed_ms(event) {
                    eprintln!("lane_trace,{gpu},{lane},{step},{rows},{label},{ms:.6}");
                }
            }
            return;
        }
        if let Some((_, _, _, origin)) = self.events.first() {
            for (step, rows, label, event) in &self.events {
                if let Ok(ms) = origin.elapsed_ms(event) {
                    eprintln!("pp_trace,{gpu},{step},{rows},{label},{ms:.6}");
                }
            }
        }
    }
}

/// Cross-device fences for an independent TP2 lane. Two unrelated sets of
/// spinning barriers can otherwise occupy the GPUs in opposite launch orders.
/// Exchange recorded events, never wait for their completion on the host.
pub struct PeerFence(
    Sender<CudaEvent>,
    Receiver<CudaEvent>,
    Arc<std::sync::atomic::AtomicBool>,
);

impl PeerFence {
    pub fn pair(active: Arc<std::sync::atomic::AtomicBool>) -> [Self; 2] {
        let (a_tx, a_rx) = std::sync::mpsc::channel();
        let (b_tx, b_rx) = std::sync::mpsc::channel();
        [Self(a_tx, b_rx, active.clone()), Self(b_tx, a_rx, active)]
    }

    fn active(&self) -> bool {
        self.2.load(std::sync::atomic::Ordering::Acquire)
    }

    fn rendezvous(&self, stream: &CudaStream) -> Result<(), String> {
        let event = stream.record_event(None).map_err(|e| e.to_string())?;
        self.0.send(event).map_err(|_| "TP peer stopped")?;
        let ready = self.1.recv().map_err(|_| "TP peer stopped")?;
        stream_wait_event_cross_ctx(stream, &ready).map_err(|e| e.to_string())
    }

    fn rendezvous_into(
        &self,
        record_stream: &CudaStream,
        wait_stream: &CudaStream,
    ) -> Result<(), String> {
        let event = record_stream.record_event(None).map_err(|e| e.to_string())?;
        self.0.send(event).map_err(|_| "TP peer stopped")?;
        let ready = self.1.recv().map_err(|_| "TP peer stopped")?;
        stream_wait_event_cross_ctx(wait_stream, &ready).map_err(|e| e.to_string())
    }
}

/// Updated between bursts, snapshotted once per stage. Never change a
/// collective schedule in the middle of a TP group.
#[derive(Default, Clone, Copy)]
pub struct ProjectionTiles {
    pub rows: usize,
    pub overlap: bool,
    pub decode_only: bool,
}

pub struct GpuWorker {
    // Rust drops fields in declaration order. Graphs can retain NCCL
    // registrations. Destroy them before the communicator, even on error.
    decode_graphs: HashMap<GraphKey, CudaGraphExec>,
    head_helper: Option<head::HeadHelper>,
    fence: Option<PeerFence>,
    pub placement: WorkerPlacement,
    pub cfg: ModelConfig,
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    copy_stream: Option<Arc<CudaStream>>,
    input_stream: Option<Arc<CudaStream>>,
    io_slots: Vec<super::ring::Slot>,
    previous_start: Option<CudaEvent>,
    drain: Option<super::ring::Drain>,
    boundary: Boundary,
    plan: KernelPlan,
    ring: bool,
    reduction_stream: Arc<CudaStream>,
    copy_pipe: Option<crate::kernels::cuda_ffi::CopyPipe>,
    tiles: Arc<std::sync::RwLock<ProjectionTiles>>,
    trace: Option<PipelineTrace>,
    trace_origin: Option<Arc<CudaEvent>>,
    pub cublas: CublasHandle,
    pub nccl: Option<NcclComm>,
    pub fused_mod: fused::gpu::LoadedModule,
    pub cuda_lib: &'static ChugCudaLib,
    pub weights: Arc<StageWeights>,
    pub kv: StageKvCache,
    pub scratch: ScratchBuffers,
    pub tp2_peer: Option<Tp2Peer>,
    pub(crate) sibling_hidden: Vec<u64>,
    pub(crate) sibling_gate: u64,
    pub tp4_peer: Option<Tp4Peer>,
    pcie_fence: Option<PeerFence>,
    pub(crate) net: Option<Sender<StageHandoff>>,
    pub(crate) link: Option<Arc<std::sync::RwLock<super::pipeline::net::Link>>>,
    tile_events: Vec<CudaEvent>,
    pub next_peer: Option<NextStagePeer>,
    pub coord_tx: Sender<WorkerOutput>,
    host_meta: Vec<SlotHostMeta>,
    graph_limit: usize,
    recent_shapes: std::collections::VecDeque<(usize, bool, Boundary, KernelPlan)>,
    warmed_decode_keys: HashSet<GraphKey>,
}

impl GpuWorker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        placement: WorkerPlacement,
        cfg: ModelConfig,
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        nccl: Option<NcclComm>,
        weights: Arc<StageWeights>,
        kv: StageKvCache,
        scratch: ScratchBuffers,
        tp2_peer: Option<Tp2Peer>,
        tp4_peer: Option<Tp4Peer>,
        pcie_fence: Option<PeerFence>,
        next_peer: Option<NextStagePeer>,
        coord_tx: Sender<WorkerOutput>,
        autotuned: AutotunedAlgos,
        tiles: Arc<std::sync::RwLock<ProjectionTiles>>,
        trace_origin: Option<Arc<CudaEvent>>,
        fence: Option<PeerFence>,
    ) -> Result<Self, String> {
        ctx.bind_to_thread()
            .map_err(|e| format!("gpu {} bind: {e}", placement.device_id))?;
        let cublas = CublasHandle::new(&ctx, autotuned)
            .map_err(|e| format!("gpu {} cublas: {e}", placement.device_id))?;
        let module = crate::kernels::load_module(&ctx)
            .map_err(|e| format!("gpu {} load kernels: {e}", placement.device_id))?;
        let fused_mod = unsafe { fused::gpu::from_module(module) }
            .map_err(|e| format!("gpu {} bind fused kernels: {e}", placement.device_id))?;
        let cuda_lib = ChugCudaLib::load()
            .map_err(|e| format!("gpu {} load libchug_cuda.so: {e}", placement.device_id))?;

        let allocate_ring = std::env::var("CHUG_PP_RING").as_deref() == Ok("1");
        let mut io_slots = Vec::new();
        let mut input_stream = None;
        let mut drain = None;
        if allocate_ring {
            for _ in &scratch.hidden_slots {
                io_slots
                    .push(super::ring::Slot::new(&stream, &scratch).map_err(|e| e.to_string())?);
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            input_stream = Some(ctx.new_stream().map_err(|e| e.to_string())?);
            if placement.is_last_stage {
                drain = Some(super::ring::Drain::new(
                    &ctx,
                    io_slots.len(),
                    scratch.max_sample_seqs,
                    placement.tp_rank,
                    coord_tx.clone(),
                )?);
            }
        }
        let copy_stream = if next_peer.is_some() || allocate_ring {
            Some(
                ctx.new_stream()
                    .map_err(|e| format!("PP copy stream: {e}"))?,
            )
        } else {
            None
        };
        let num_slots = scratch.hidden_slots.len();
        let mut host_meta = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            let mut host = SlotHostMeta::default();
            if weights.host_embed.is_some() {
                host.embedding = Some(cuda_core::PinnedHostBuffer::zeroed(
                    &ctx, scratch.max_batch_tokens * cfg.hidden_size,
                ).map_err(|e| format!("pinned embedding rows: {e}"))?);
            }
            host_meta.push(host);
        }

        Ok(Self {
            fence,
            copy_pipe: None,
            reduction_stream: ctx.new_stream_with_priority(
                if std::env::var("CHUG_REDUCE_PRIORITY").as_deref() == Ok("high") { -1 } else { 0 }
            ).map_err(|e| format!("TP stream: {e}"))?,
            tiles,
            placement,
            cfg,
            ctx,
            stream,
            copy_stream,
            input_stream,
            io_slots,
            previous_start: None,
            drain,
            boundary: Boundary::Dma,
            plan: KernelPlan::default(),
            ring: false,
            trace: (trace_origin.is_some()
                || std::env::var("CHUG_RING_TRACE").as_deref() == Ok("1")
                || (next_peer.is_some() && std::env::var("CHUG_PP_TRACE").as_deref() == Ok("1")))
            .then(PipelineTrace::default),
            trace_origin,
            cublas,
            nccl,
            fused_mod,
            cuda_lib,
            weights,
            kv,
            scratch,
            tp2_peer,
            sibling_hidden: Vec::new(),
            sibling_gate: 0,
            tp4_peer,
            pcie_fence,
            net: None,
            link: None,
            tile_events: Vec::new(),
            next_peer,
            coord_tx,
            host_meta,
            graph_limit: std::env::var("CHUG_GRAPH_SHAPES")
                .map_or(Ok(0), |s| s.parse::<usize>())
                .map_err(|_| "CHUG_GRAPH_SHAPES must be a nonnegative integer")?,
            recent_shapes: Default::default(),
            warmed_decode_keys: HashSet::new(),
            decode_graphs: HashMap::new(),
            head_helper: None,
        })
    }

    pub fn run_loop(
        &mut self,
        cmd_rx: Option<Receiver<WorkerCommand>>,
        handoff_rx: Option<Receiver<StageHandoff>>,
        stage0_order_tx: Option<Vec<Sender<bool>>>,
        stage0_order_rx: Option<Receiver<bool>>,
    ) {
        if let Err(e) = self.ctx.bind_to_thread() {
            let _ = self
                .coord_tx
                .send(WorkerOutput::Error(format!("bind_to_thread: {e}")));
            return;
        }

        if self.placement.is_first_stage {
            let rx = cmd_rx.expect("stage 0 must have cmd_rx");
            let mut pending_handoffs: std::collections::VecDeque<StageHandoff> =
                std::collections::VecDeque::new();
            let mut pending_cmds: std::collections::VecDeque<MicrobatchMeta> =
                std::collections::VecDeque::new();
            let mut shutdown = false;

            if let Some(order_rx) = stage0_order_rx {
                // Non-leader TP rank on Stage 0 with v_stages > 1: follow leader's exact
                // `(is_handoff)` schedule so all TP ranks stay 100% lockstep across v_stages.
                while let Ok(is_handoff) = order_rx.recv() {
                    if is_handoff {
                        while pending_handoffs.is_empty() {
                            match rx.recv() {
                                Ok(WorkerCommand::RunMicrobatch(m)) => pending_cmds.push_back(m),
                                Ok(WorkerCommand::RunHandoff(h)) => pending_handoffs.push_back(h),
                                Ok(WorkerCommand::Shutdown) | Err(_) => break,
                            }
                        }
                        if let Some(handoff) = pending_handoffs.pop_front() {
                            if let Err(e) =
                                self.execute_stage(handoff.meta, Some(handoff.ready_event))
                            {
                                let _ = self.coord_tx.send(WorkerOutput::Error(e));
                                break;
                            }
                        } else {
                            break;
                        }
                    } else {
                        while pending_cmds.is_empty() {
                            match rx.recv() {
                                Ok(WorkerCommand::RunMicrobatch(m)) => pending_cmds.push_back(m),
                                Ok(WorkerCommand::RunHandoff(h)) => pending_handoffs.push_back(h),
                                Ok(WorkerCommand::Shutdown) | Err(_) => break,
                            }
                        }
                        if let Some(meta) = pending_cmds.pop_front() {
                            if let Err(e) = self.execute_stage(meta, None) {
                                let _ = self.coord_tx.send(WorkerOutput::Error(e));
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            } else {
                loop {
                    if pending_handoffs.is_empty() && pending_cmds.is_empty() {
                        if shutdown {
                            break;
                        }
                        match rx.recv() {
                            Ok(WorkerCommand::RunMicrobatch(meta)) => pending_cmds.push_back(meta),
                            Ok(WorkerCommand::RunHandoff(h)) => pending_handoffs.push_back(h),
                            Ok(WorkerCommand::Shutdown) | Err(_) => break,
                        }
                    }
                    while let Ok(cmd) = rx.try_recv() {
                        match cmd {
                            WorkerCommand::RunMicrobatch(meta) => pending_cmds.push_back(meta),
                            WorkerCommand::RunHandoff(h) => pending_handoffs.push_back(h),
                            WorkerCommand::Shutdown => shutdown = true,
                        }
                    }
                    // Always prioritize returning virtual stages (`v_stage > 0`) in FIFO order
                    // so slots drain promptly without deadlock while preserving causal KV order.
                    if let Some(handoff) = pending_handoffs.pop_front() {
                        if let Some(txs) = &stage0_order_tx {
                            for tx in txs {
                                let _ = tx.send(true);
                            }
                        }
                        if let Err(e) =
                            self.execute_stage(handoff.meta, Some(handoff.ready_event))
                        {
                            let _ = self.coord_tx.send(WorkerOutput::Error(e));
                            break;
                        }
                    } else if let Some(meta) = pending_cmds.pop_front() {
                        if let Some(txs) = &stage0_order_tx {
                            for tx in txs {
                                let _ = tx.send(false);
                            }
                        }
                        if let Err(e) = self.execute_stage(meta, None) {
                            let _ = self.coord_tx.send(WorkerOutput::Error(e));
                            break;
                        }
                    }
                }
            }
        } else {
            let rx = handoff_rx.expect("non-first stage must have handoff_rx");
            while let Ok(handoff) = rx.recv() {
                if let Err(e) = self.execute_stage(handoff.meta, Some(handoff.ready_event)) {
                    let _ = self.coord_tx.send(WorkerOutput::Error(e));
                    break;
                }
            }
        }

        let _ = self.stream.synchronize();
        let _ = self.reduction_stream.synchronize();
        if let Some(input) = &self.input_stream {
            let _ = input.synchronize();
        }
        if let Some(copy) = &self.copy_stream {
            let _ = copy.synchronize();
        }
        if let Some(trace) = &self.trace {
            trace.report(
                self.placement.device_id as usize,
                self.trace_origin.as_deref(),
                &self.stream,
            );
        }
    }

    /// Column-sliced (`N-split`) dual-stream overlapped GEMM + NCCL AllReduce + fused RMSNorm.
    ///
    /// Splits the output dimension `H` into `slices` contiguous column chunks (`H / slices`),
    /// reading each weight row exactly 1.0x (zero extra weight bandwidth) while overlapping
    /// NCCL AllReduce of completed column slices on `reduction_stream` with the remaining
    /// GEMM slices on `stream`.
    fn project_nsplit_allreduce_rmsnorm(
        &mut self,
        layer: usize,
        slot: usize,
        m: usize,
        m_gemm: usize,
        slices: usize,
        is_mlp: bool,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let h_s = h / slices;
        let k = if is_mlp {
            self.cfg.intermediate_size / self.placement.tp_size
        } else {
            (self.cfg.num_attention_heads / self.placement.tp_size) * self.cfg.head_dim
        };
        let x_ptr = if is_mlp {
            self.scratch.swiglu_buf.cu_deviceptr()
        } else {
            self.scratch.attn_out_buf.cu_deviceptr()
        };
        let w_base = if is_mlp {
            self.weights.layers[layer].down_proj.cu_deviceptr()
        } else {
            self.weights.layers[layer].o_proj.cu_deviceptr()
        };
        let out_base = self.scratch.proj_out_bufs[usize::from(is_mlp)].cu_deviceptr();
        let tp4_dma = std::env::var("CHUG_TP4_DMA").as_deref() == Ok("1");

        if tp4_dma {
            // Zero-SM hardware DMA overlap: NVLink pair sum -> cuMemcpyPeerAsync on reduction_stream
            // overlapped with remaining GEMM slices on compute stream -> local fused RMSNorm!
            let peer = self
                .tp4_peer
                .as_ref()
                .ok_or("CHUG_TP4_DMA requires tp4_peer")?;
            let ps_base = self
                .scratch
                .pair_sum_bufs
                .as_ref()
                .ok_or("missing pair_sum_bufs")?[usize::from(is_mlp)]
                .cu_deviceptr();
            let pr_base = self
                .scratch
                .pcie_recv_bufs
                .as_ref()
                .ok_or("missing pcie_recv_bufs")?[usize::from(is_mlp)]
                .cu_deviceptr();
            let nv_peer_out_base = peer.nvlink_proj_out_ptrs[usize::from(is_mlp)];
            let pcie_peer_recv_base = peer.pcie_recv_ptrs[usize::from(is_mlp)];
            let local_nv_flag = self.scratch.ar_flag.cu_deviceptr();
            let local_pcie_flag = local_nv_flag + 8;

            for s in 0..slices {
                let w_ptr = w_base + ((s * h_s * k) * 2) as u64;
                let off_bytes = ((s * m_gemm * h_s) * 2) as u64;
                let y_ptr = out_base + off_bytes;
                let nv_peer_y = nv_peer_out_base + off_bytes;
                let ps_ptr = ps_base + off_bytes;
                let pcie_dst = pcie_peer_recv_base + off_bytes;

                unsafe {
                    self.cublas
                        .linear_raw::<Bf16>(
                            &self.stream,
                            x_ptr,
                            w_ptr,
                            y_ptr,
                            m_gemm,
                            h_s,
                            k,
                            1.0,
                            0.0,
                        )
                        .map_err(|e| format!("layer {layer} dma-nsplit gemm slice {s}: {e}"))?;
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_nv_flag, peer.nvlink_flag_ptr)
                        .map_err(|e| format!("layer {layer} dma-nsplit nv barrier {s}: {e}"))?;
                    self.cuda_lib
                        .p2p_pair_sum_vec8(&self.stream, y_ptr, nv_peer_y, ps_ptr, m * h_s)
                        .map_err(|e| format!("layer {layer} dma-nsplit nv sum {s}: {e}"))?;
                }
                let ev_nv = self
                    .stream
                    .record_event(None)
                    .map_err(|e| format!("dma-nsplit record ev_nv[{s}]: {e}"))?;
                stream_wait_event_cross_ctx(&self.reduction_stream, &ev_nv)
                    .map_err(|e| format!("dma-nsplit dma wait ev_nv[{s}]: {e}"))?;
                unsafe {
                    memcpy_peer_async(
                        pcie_dst,
                        &peer.pcie_ctx,
                        ps_ptr,
                        &self.ctx,
                        m * h_s * 2,
                        &self.reduction_stream,
                    )
                    .map_err(|e| format!("layer {layer} dma-nsplit pcie dma {s}: {e}"))?;
                }
            }

            let ev_dma_done = self
                .reduction_stream
                .record_event(None)
                .map_err(|e| format!("dma-nsplit record ev_dma_done: {e}"))?;
            stream_wait_event_cross_ctx(&self.stream, &ev_dma_done)
                .map_err(|e| format!("dma-nsplit compute wait ev_dma_done: {e}"))?;
            if let Some(fence) = self.pcie_fence.as_ref() {
                fence.rendezvous_into(&self.reduction_stream, &self.stream)?;
            } else {
                unsafe {
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_pcie_flag, peer.pcie_flag_ptr)
                        .map_err(|e| format!("layer {layer} dma-nsplit pcie barrier: {e}"))?;
                }
            }

            let hidden_ptr = self.scratch.hidden_slots[slot].cu_deviceptr();
            let norm_ptr = self.scratch.norm_buf.cu_deviceptr();
            let eps = self.cfg.rms_norm_eps;
            let num_local = self.weights.layers.len();

            if !is_mlp {
                let w_norm = self.weights.layers[layer]
                    .post_attention_layernorm
                    .cu_deviceptr();
                unsafe {
                    self.cuda_lib
                        .sliced_add2_rmsnorm_vec8(
                            &self.stream,
                            hidden_ptr,
                            ps_base,
                            pr_base,
                            w_norm,
                            norm_ptr,
                            m,
                            m_gemm,
                            h,
                            h_s,
                            eps,
                        )
                        .map_err(|e| format!("layer {layer} sliced_add2_rmsnorm(post): {e}"))?;
                }
            } else if layer + 1 < num_local {
                let w_norm = self.weights.layers[layer + 1]
                    .input_layernorm
                    .cu_deviceptr();
                unsafe {
                    self.cuda_lib
                        .sliced_add2_rmsnorm_vec8(
                            &self.stream,
                            hidden_ptr,
                            ps_base,
                            pr_base,
                            w_norm,
                            norm_ptr,
                            m,
                            m_gemm,
                            h,
                            h_s,
                            eps,
                        )
                        .map_err(|e| format!("layer {layer} sliced_add2_rmsnorm(next): {e}"))?;
                }
            } else {
                unsafe {
                    self.cuda_lib
                        .sliced_add2_inplace_vec8(
                            &self.stream,
                            hidden_ptr,
                            ps_base,
                            pr_base,
                            m,
                            m_gemm,
                            h,
                            h_s,
                        )
                        .map_err(|e| format!("layer {layer} sliced_add2_inplace: {e}"))?;
                }
            }
            return Ok(());
        }

        let nccl = self
            .nccl
            .as_mut()
            .ok_or("project_nsplit_allreduce_rmsnorm requires nccl")?;

        for s in 0..slices {
            let w_ptr = w_base + ((s * h_s * k) * 2) as u64;
            let y_ptr = out_base + ((s * m_gemm * h_s) * 2) as u64;
            unsafe {
                self.cublas
                    .linear_raw::<Bf16>(&self.stream, x_ptr, w_ptr, y_ptr, m_gemm, h_s, k, 1.0, 0.0)
                    .map_err(|e| format!("layer {layer} nsplit gemm slice {s}: {e}"))?;
            }
            let ev_gemm = self
                .stream
                .record_event(None)
                .map_err(|e| format!("nsplit record ev_gemm[{s}]: {e}"))?;
            stream_wait_event_cross_ctx(&self.reduction_stream, &ev_gemm)
                .map_err(|e| format!("nsplit comm wait ev_gemm[{s}]: {e}"))?;
            unsafe {
                nccl.all_reduce_raw::<Bf16>(
                    y_ptr,
                    y_ptr,
                    m * h_s,
                    NcclRedOp::Sum,
                    &self.reduction_stream,
                )
                .map_err(|e| format!("layer {layer} nsplit all_reduce slice {s}: {e}"))?;
            }
        }

        let ev_comm_done = self
            .reduction_stream
            .record_event(None)
            .map_err(|e| format!("nsplit record ev_comm_done: {e}"))?;
        stream_wait_event_cross_ctx(&self.stream, &ev_comm_done)
            .map_err(|e| format!("nsplit compute wait ev_comm_done: {e}"))?;

        let hidden_ptr = self.scratch.hidden_slots[slot].cu_deviceptr();
        let norm_ptr = self.scratch.norm_buf.cu_deviceptr();
        let eps = self.cfg.rms_norm_eps;
        let num_local = self.weights.layers.len();

        if !is_mlp {
            let w_norm = self.weights.layers[layer]
                .post_attention_layernorm
                .cu_deviceptr();
            unsafe {
                self.cuda_lib
                    .sliced_add_rmsnorm_vec8(
                        &self.stream,
                        hidden_ptr,
                        out_base,
                        w_norm,
                        norm_ptr,
                        m,
                        m_gemm,
                        h,
                        h_s,
                        eps,
                    )
                    .map_err(|e| format!("layer {layer} sliced_add_rmsnorm(post): {e}"))?;
            }
        } else if layer + 1 < num_local {
            let w_norm = self.weights.layers[layer + 1]
                .input_layernorm
                .cu_deviceptr();
            unsafe {
                self.cuda_lib
                    .sliced_add_rmsnorm_vec8(
                        &self.stream,
                        hidden_ptr,
                        out_base,
                        w_norm,
                        norm_ptr,
                        m,
                        m_gemm,
                        h,
                        h_s,
                        eps,
                    )
                    .map_err(|e| format!("layer {layer} sliced_add_rmsnorm(next): {e}"))?;
            }
        } else {
            unsafe {
                self.cuda_lib
                    .sliced_add_inplace_vec8(&self.stream, hidden_ptr, out_base, m, m_gemm, h, h_s)
                    .map_err(|e| format!("layer {layer} sliced_add_inplace: {e}"))?;
            }
        }
        Ok(())
    }

    fn execute_stage(
        &mut self,
        meta: MicrobatchMeta,
        incoming_event: Option<CudaEvent>,
    ) -> Result<(), String> {
        let slot = meta.slot;
        self.ring = meta.ring;
        self.plan = meta.plan;
        if self.plan.tree_stream && self.copy_pipe.is_none() {
            self.copy_pipe = Some(crate::kernels::cuda_ffi::CopyPipe::new(&self.stream)?);
        }
        self.cublas.skip_prefill_tuning = self.plan.skip_prefill_tuning;
        self.boundary = if meta.boundary.cut() {
            // Resolve fallback before graph lookup. A missing projection
            // shape sends the entire step down the ordinary cuBLAS path.
            let lib = crate::kernels::cuda_ffi::Cutlass::load()?;
            let has = |k| lib.plan(meta.n_tokens, self.cfg.hidden_size, k).is_some();
            if (matches!(
                meta.boundary,
                Boundary::CutDecode | Boundary::CutLocalDecode
            ) && !meta.sample_all_sequential)
                || !has(self.cfg.intermediate_size / 2)
                || !has(self.cfg.num_attention_heads * self.cfg.head_dim / 2)
            {
                Boundary::Dma
            } else if meta.boundary == Boundary::CutDecode {
                Boundary::CutPeer
            } else if meta.boundary == Boundary::CutLocalDecode {
                Boundary::CutLocal
            } else {
                meta.boundary
            }
        } else if self.next_peer.is_some() || meta.boundary.layer() {
            meta.boundary
        } else {
            Boundary::Dma
        };
        if self.ring {
            self.io_slots[slot].swap(&mut self.scratch);
        }
        let result = self.run_slot(meta, incoming_event);
        if self.ring {
            self.io_slots[slot].swap(&mut self.scratch);
        }
        result
    }

    fn use_host_embedding(&self) -> bool {
        self.weights.host_embed.is_some()
            && (self.plan.host_embed || self.weights.embed_tokens.is_none())
    }

    /// Only the gathered rows cross PCIe. Each TP sibling sees the complete
    /// vectors and can skip the embedding reduction. The slot's pinned buffer
    /// remains live until all downstream ranks acknowledge completion.
    fn upload_embeddings(&mut self, slot: usize, tokens: &[u32]) -> Result<(), String> {
        let table = self.weights.host_embed.as_ref().ok_or("missing host embeddings")?;
        let width = self.cfg.hidden_size;
        let stage = self.host_meta[slot].embedding.as_mut().ok_or("missing embedding slot")?;
        let rows = &mut stage.as_mut_slice()[..tokens.len() * width];
        for (&id, row) in tokens.iter().zip(rows.chunks_exact_mut(width)) {
            let start = id as usize * width;
            row.copy_from_slice(table.get(start..start+width).ok_or("invalid embedding id")?);
        }
        unsafe {
            memcpy_htod_prefix(
                self.scratch.hidden_slots[slot].cu_deviceptr(), rows, &self.stream, false,
            )
        }.map_err(|e| format!("upload embedding rows: {e}"))
    }

    fn run_slot(
        &mut self,
        meta: MicrobatchMeta,
        incoming_event: Option<CudaEvent>,
    ) -> Result<(), String> {
        let slot = meta.slot;
        let m = meta.n_tokens;

        if m == 0 || m > self.scratch.max_batch_tokens {
            return Err(format!(
                "invalid microbatch token count m={m} (max={})",
                self.scratch.max_batch_tokens
            ));
        }

        // Keep host slices alive in `self.host_meta[slot]` for async H2D copies.
        self.host_meta[slot].positions = meta.positions;
        self.host_meta[slot].seq_ids = meta.seq_ids;
        self.host_meta[slot].sample_indices = meta.sample_indices;

        if self.ring {
            let input = self.input_stream.as_ref().unwrap();
            // Stage only one batch ahead. Once B can compute, upload A
            // while C travels downstream. No wait for B to finish.
            if let Some(start) = self.previous_start.take() {
                stream_wait_event_cross_ctx(input, &start).map_err(|e| e.to_string())?;
            }
            let host = &self.host_meta[slot];
            if let Some(t) = &mut self.trace {
                t.mark(input, meta.step_id, m, "input_start")?;
            }
            self.io_slots[slot].upload(
                input,
                &self.scratch,
                [
                    &meta.token_ids,
                    &host.positions,
                    &host.seq_ids,
                    if self.placement.is_last_stage && !meta.sample_all_sequential {
                        &host.sample_indices
                    } else {
                        &[]
                    },
                ],
            )?;
            if let Some(t) = &mut self.trace {
                t.mark(input, meta.step_id, m, "input_end")?;
            }
            let ready = input.record_event(None).map_err(|e| e.to_string())?;
            stream_wait_event_cross_ctx(&self.stream, &ready).map_err(|e| e.to_string())?;
        }
        // If receiving from previous stage, make our stream wait on the P2P transfer event.
        if let Some(ev) = incoming_event {
            stream_wait_event_cross_ctx(&self.stream, &ev)
                .map_err(|e| format!("stream.wait(incoming): {e}"))?;
        }

        let from_host = self.placement.is_first_stage && meta.v_stage == 0 && self.use_host_embedding();
        if from_host {
            if meta.token_ids.len() != m { return Err("invalid number of embedding rows".into()); }
            self.upload_embeddings(slot, &meta.token_ids)?;
        }

        if !self.ring {
            unsafe {
                memcpy_htod_prefix(
                    self.scratch.positions.cu_deviceptr(),
                    &self.host_meta[slot].positions,
                    &self.stream,
                    false,
                )
                .map_err(|e| format!("htod positions: {e}"))?;
                memcpy_htod_prefix(
                    self.scratch.seq_ids.cu_deviceptr(),
                    &self.host_meta[slot].seq_ids,
                    &self.stream,
                    false,
                )
                .map_err(|e| format!("htod seq_ids: {e}"))?;
            }

            // Stage 0 (v_stage == 0): copy token_ids H2D before compute/graph launch.
            if self.placement.is_first_stage && meta.v_stage == 0 && !from_host {
                self.host_meta[slot].token_ids = meta.token_ids;
                unsafe {
                    memcpy_htod_prefix(
                        self.scratch.token_ids.cu_deviceptr(),
                        &self.host_meta[slot].token_ids,
                        &self.stream,
                        false,
                    )
                    .map_err(|e| format!("htod token_ids: {e}"))?;
                }
            }
        }
        if let Some(trace) = &mut self.trace {
            let label = match (&self.trace_origin, meta.sample_all_sequential) {
                (Some(_), true) => "decode_start",
                (Some(_), false) => "prefill_start",
                _ => "compute_start",
            };
            trace.mark(&self.stream, meta.step_id, m, label)?;
        }

        if self.ring && self.placement.is_first_stage {
            self.previous_start = Some(self.stream.record_event(None).map_err(|e| e.to_string())?);
        }

        // Fast path: replay cached CUDA Graph for steady-state decode (TP1/PP4, TP2+PP2, and TP4 small-m P2P)!
        let can_graph = !self.fence.as_ref().is_some_and(PeerFence::active)
            && meta.sample_all_sequential
            && (self.placement.tp_size == 1
                || self.tp2_peer.is_some()
                || (self.tp4_peer.is_some() && (m <= 16 || self.plan.graph4)))
            && std::env::var("CHUG_PROFILE").as_deref() != Ok("1");
        let graph_key = (slot, m, meta.v_stage, self.ring, self.boundary, self.plan);

        if can_graph {
            // Keep slots of a given decode shape together: dropping individual
            // slot graphs can induce a miss on every step of a round robin.
            if self.graph_limit > 0 {
                let shape = (m, self.ring, self.boundary, self.plan);
                if self.recent_shapes.back() != Some(&shape) {
                    self.recent_shapes.retain(|s| s != &shape);
                    if self.recent_shapes.len() == self.graph_limit {
                        let old = self.recent_shapes.pop_front().unwrap();
                        let keep = |&(_, rows, _, ring, boundary, plan): &GraphKey| {
                            (rows, ring, boundary, plan) != old
                        };
                        self.decode_graphs.retain(|key, _| keep(key));
                        self.warmed_decode_keys.retain(keep);
                    }
                    self.recent_shapes.push_back(shape);
                }
            }
            if let Some(graph) = self.decode_graphs.get(&graph_key) {
                graph
                    .launch(&self.stream)
                    .map_err(|e| format!("graph.launch: {e}"))?;
                return self.finish_stage_after_compute(
                    slot,
                    meta.step_id,
                    m,
                    meta.sample_all_sequential,
                    meta.overlap,
                    meta.v_stage,
                );
            }
        }

        let capturing = can_graph && self.warmed_decode_keys.contains(&graph_key);
        if capturing {
            stream_begin_capture(&self.stream).map_err(|e| format!("stream_begin_capture: {e}"))?;
        }

        self.enqueue_stage_compute(slot, m, meta.sample_all_sequential, meta.step_id, meta.v_stage)?;

        if capturing {
            let graph = stream_end_capture_instantiate(&self.stream, &self.ctx)
                .map_err(|e| format!("stream_end_capture: {e}"))?;
            graph
                .launch(&self.stream)
                .map_err(|e| format!("graph.launch(first): {e}"))?;
            self.decode_graphs.insert(graph_key, graph);
        } else if can_graph {
            self.warmed_decode_keys.insert(graph_key);
        }

        self.finish_stage_after_compute(
            slot,
            meta.step_id,
            m,
            meta.sample_all_sequential,
            meta.overlap,
            meta.v_stage,
        )
    }

    // A row tile owns its full hidden dimension, so its TP sum (and TP2
    // residual + RMSNorm) can finish independently of all later rows.
    fn project_tiles(
        &mut self,
        layer: usize,
        slot: usize,
        rows: usize,
        tile: usize,
        down: bool,
        overlap: bool,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let tp = self.placement.tp_size;
        let weights = &self.weights.layers[layer];
        let (x, w, k) = if down {
            (
                &self.scratch.swiglu_buf,
                &weights.down_proj,
                self.cfg.intermediate_size / tp,
            )
        } else {
            (
                &self.scratch.attn_out_buf,
                &weights.o_proj,
                self.cfg.num_attention_heads / tp * self.cfg.head_dim,
            )
        };
        let index = usize::from(down);
        let output = self.scratch.proj_out_bufs[index].cu_deviceptr();
        let reduce = if overlap {
            &self.reduction_stream
        } else {
            &self.stream
        };
        let bytes = std::mem::size_of::<Bf16>();
        for start in (0..rows).step_by(tile) {
            let len = tile.min(rows - start);
            let offset = (start * h * bytes) as u64;
            // Only real rows are used. The final tile may be short.
            unsafe {
                self.cublas
                    .linear_raw::<Bf16>(
                        &self.stream,
                        x.cu_deviceptr() + (start * k * bytes) as u64,
                        w.cu_deviceptr(),
                        output + offset,
                        len,
                        h,
                        k,
                        1.0,
                        0.0,
                    )
                    .map_err(|e| format!("layer {layer} tile projection: {e}"))?;
            }
            if overlap {
                let ready = self.stream.record_event(None).map_err(|e| e.to_string())?;
                stream_wait_event_cross_ctx(reduce, &ready).map_err(|e| e.to_string())?;
            }
            if let Some(peer) = self.tp2_peer.as_ref() {
                let norm = if down {
                    &self.weights.layers[layer + 1].input_layernorm
                } else {
                    &weights.post_attention_layernorm
                };
                if let Some(fence) = self.fence.as_ref().filter(|f| f.active()) {
                    fence.rendezvous(reduce)?;
                } else {
                    unsafe {
                        self.cuda_lib.p2p_barrier_2gpu(
                            reduce,
                            self.scratch.ar_flag.cu_deviceptr(),
                            peer.flag_ptr,
                        )?;
                    }
                }
                unsafe {
                    self.cuda_lib.p2p_add2_rmsnorm_vec8(
                        reduce,
                        self.scratch.hidden_slots[slot].cu_deviceptr() + offset,
                        output + offset,
                        peer.proj_out_ptrs[index] + offset,
                        norm.cu_deviceptr(),
                        self.scratch.norm_buf.cu_deviceptr() + offset,
                        len,
                        h,
                        self.cfg.rms_norm_eps,
                    )?;
                }
            } else {
                let comm = self.nccl.as_mut().ok_or("missing tile communicator")?;
                unsafe {
                    comm.all_reduce_raw::<Bf16>(
                        output + offset,
                        output + offset,
                        len * h,
                        NcclRedOp::Sum,
                        reduce,
                    )
                    .map_err(|e| format!("layer {layer} tile reduce: {e}"))?;
                }
            }
        }
        if !overlap {
            return Ok(());
        }
        // Rejoin before the next layer reads normalized rows or reuses scratch.
        let done = reduce.record_event(None).map_err(|e| e.to_string())?;
        stream_wait_event_cross_ctx(&self.stream, &done).map_err(|e| e.to_string())
    }

    // The previous SwiGLU has consumed gate_up before the second rank arrives.
    // Both ranks fence before reading the FP32 sums or reusing that workspace.
    fn layer_project(&self, l: usize, slot: usize, m: usize, down: bool) -> Result<(), String> {
        let peer = self.tp2_peer.as_ref().ok_or("layer fusion requires TP2")?;
        let weights = &self.weights.layers[l];
        let h = self.cfg.hidden_size;
        let last = down && l + 1 == self.weights.layers.len();
        let (x, w, k) = if down {
            (
                &self.scratch.swiglu_buf,
                &weights.down_proj,
                self.cfg.intermediate_size / 2,
            )
        } else {
            (
                &self.scratch.attn_out_buf,
                &weights.o_proj,
                self.cfg.num_attention_heads * self.cfg.head_dim / 2,
            )
        };
        let residual = self.scratch.hidden_slots[slot].cu_deviceptr();
        let partner = self.sibling_hidden[slot];
        let args = crate::kernels::cuda_ffi::BoundaryArgs {
            x: x.cu_deviceptr(),
            w: w.cu_deviceptr(),
            residual,
            peer_residual: partner,
            partial: self.scratch.proj_out_bufs[down as usize].cu_deviceptr(),
            peer_partial: peer.proj_out_ptrs[down as usize],
            out: if last {
                residual
            } else {
                self.scratch.gate_up_buf.cu_deviceptr()
            },
            peer_out: if last { partner } else { self.sibling_gate },
            arrivals: 16
                + if self.placement.tp_rank == 0 {
                    self.scratch.ar_flag.cu_deviceptr()
                } else {
                    peer.flag_ptr
                },
            m: m as i32,
            n: h as i32,
            k: k as i32,
        };
        if self.boundary.cut() {
            let lib = crate::kernels::cuda_ffi::Cutlass::load()?;
            let id = lib.plan(m, h, k).ok_or("missing CUTLASS plan")?;
            let remote = if self.boundary == Boundary::CutPeer {
                let ptr = peer.mirror[down as usize];
                if ptr == 0 {
                    return Err("CUTLASS mirror was not allocated".into());
                }
                ptr
            } else {
                0
            };
            return unsafe { lib.run(&self.stream, args, remote, id) };
        }
        let mode = if self.boundary == Boundary::LayerLocal {
            0
        } else if last {
            2
        } else {
            4
        };
        unsafe { self.cuda_lib.boundary(&self.stream, args, mode) }
    }

    /// Preserve the order of both pair sums in the residual kernel. The
    /// remote operand may be a peer pointer, or one of two alternating
    /// receive buffers in this rank's local memory.
    fn small_pair_sum(&self,peer:&Tp4Peer,rows:usize,index:usize) -> Result<u64,String> {
        let args=self.tree_args(0,rows,index)?;
        let mode=self.plan.small_pair;
        if mode>0 {
            unsafe{ self.cuda_lib.tp4_pairs(&self.stream,args,peer.nvlink_recv_ptrs[index],mode)?; }
            if mode>1 {return Ok(args.incoming);}
        } else {
            unsafe {
                self.cuda_lib.p2p_barrier_2gpu(&self.stream,args.flags,peer.nvlink_flag_ptr)?;
                self.cuda_lib.p2p_pair_sum_vec8(
                    &self.stream,args.local,args.sibling,args.partial,args.elements as usize,
                )?;
                self.cuda_lib.p2p_barrier_2gpu(&self.stream,args.flags+8,peer.pcie_flag_ptr)?;
            }
        }
        Ok(peer.pcie_pair_sum_ptrs[index])
    }

    fn tree_reduce(&self, m: usize, index: usize) -> Result<(), String> {
        let args = self.tree_args(0, m, index)?;
        if self.plan.tree_copy {
            let exchange = interleave::Exchange {
                peer: self.tp4_peer.as_ref().ok_or("missing TP4 peer")?,
                fast: self.fence.as_ref().ok_or("missing TP4 sibling fence")?,
                slow: self.pcie_fence.as_ref().ok_or("missing TP4 cross-pair fence")?,
                lib: self.cuda_lib,
            };
            return exchange.sum(&self.stream, &self.stream, args);
        }
        unsafe { self.cuda_lib.tp4_reduce(&self.stream, args, self.copy_pipe.as_ref()) }
    }

    fn tree_args(&self, start: usize, m: usize, index: usize)
        -> Result<crate::kernels::cuda_ffi::Tp4Reduce, String>
    {
        let peer = self.tp4_peer.as_ref().ok_or("tree4 requires TP4 peer access")?;
        let sc = &self.scratch;
        let offset = (start * self.cfg.hidden_size * 2) as u64;
        Ok(crate::kernels::cuda_ffi::Tp4Reduce {
            local: sc.proj_out_bufs[index].cu_deviceptr() + offset,
            sibling: peer.nvlink_proj_out_ptrs[index] + offset,
            partial: sc.pair_sum_bufs.as_ref().ok_or("missing TP4 scratch")?[index].cu_deviceptr() + offset,
            incoming: sc.pcie_recv_bufs.as_ref().ok_or("missing TP4 receive buffer")?[index].cu_deviceptr() + offset,
            remote: peer.pcie_recv_ptrs[index] + offset,
            flags: sc.ar_flag.cu_deviceptr(),
            sibling_flag: peer.nvlink_flag_ptr,
            remote_flag: peer.pcie_flag_ptr,
            rank: self.placement.tp_rank as i32,
            elements: (m * self.cfg.hidden_size).try_into().map_err(|_| "TP4 tensor too large")?,
            use_dma: self.plan.tree_dma as i32 + self.plan.tree_stream as i32,
        })
    }

    fn enqueue_stage_compute(
        &mut self,
        slot: usize,
        m: usize,
        sample_all_sequential: bool,
        step_id: usize,
        v_stage: usize,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let n_q_local = self.cfg.num_attention_heads / self.placement.tp_size;
        let n_kv_local = self.cfg.num_key_value_heads / self.placement.tp_size;
        let inter_local = self.cfg.intermediate_size / self.placement.tp_size;
        let hd = self.cfg.head_dim;
        let qkv_dim = (n_q_local + 2 * n_kv_local) * hd;
        let q_dim = n_q_local * hd;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let norm_threads: u32 = if h >= 512 { 512 } else { 256 };
        let (l_start, l_end) = self.placement.vstage_local_ranges[v_stage];
        let num_local = l_end - l_start;
        let is_first_vstage = self.placement.is_first_stage && v_stage == 0;
        let is_last_vstage = self.placement.is_last_stage && v_stage + 1 >= self.placement.v_stages();

        let launch_p2p_barrier = self
            .fused_mod
            .prepare_p2p_barrier_2gpu(LaunchConfig1D::new(1, 1, 0))
            .map_err(|e| format!("prepare p2p_barrier_2gpu: {e}"))?;

        // Stage 0 (v_stage 0): vocab-parallel embedding lookup + TP all-reduce + initial input_layernorm.
        if is_first_vstage && !self.use_host_embedding() {
            let embed = self
                .weights
                .embed_tokens
                .as_ref()
                .ok_or("missing embed_tokens on stage 0")?;
            let launch_emb = self
                .fused_mod
                .prepare_embed_lookup::<Bf16>(LaunchConfig1D::new(m as u32, 256, 0))
                .map_err(|e| format!("prepare embed_lookup: {e}"))?;

            let tp4_dma_emb = std::env::var("CHUG_TP4_DMA").as_deref() == Ok("1");
            if let Some(peer) = self.tp4_peer.as_ref().filter(|_| m <= 16 || tp4_dma_emb || self.plan.tree4) {
                let ps_bufs = self
                    .scratch
                    .pair_sum_bufs
                    .as_ref()
                    .ok_or("missing pair_sum_bufs for tp4")?;
                let local_nv_flag = self.scratch.ar_flag.cu_deviceptr();
                let local_pcie_flag = local_nv_flag + 8;
                self.fused_mod
                    .embed_lookup::<Bf16>(
                        &self.stream,
                        &launch_emb,
                        &self.scratch.token_ids,
                        embed,
                        &mut self.scratch.embed_buf,
                        m as u32,
                        h as u32,
                        self.weights.vocab_start as u32,
                        self.weights.vocab_end as u32,
                    )
                    .map_err(|e| format!("launch embed_lookup(tp4): {e}"))?;
                unsafe {
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_nv_flag, peer.nvlink_flag_ptr)
                        .map_err(|e| format!("embed nvlink barrier: {e}"))?;
                    self.cuda_lib
                        .p2p_pair_sum_vec8(
                            &self.stream,
                            self.scratch.embed_buf.cu_deviceptr(),
                            peer.nvlink_embed_ptr,
                            ps_bufs[1].cu_deviceptr(),
                            m * h,
                        )
                        .map_err(|e| format!("embed nvlink pair_sum: {e}"))?;
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_pcie_flag, peer.pcie_flag_ptr)
                        .map_err(|e| format!("embed pcie barrier: {e}"))?;
                }
                let launch_esr = self
                    .fused_mod
                    .prepare_p2p_embed_sum_rmsnorm::<Bf16>(LaunchConfig1D::new(
                        m as u32,
                        norm_threads,
                        0,
                    ))
                    .map_err(|e| format!("prepare p2p_embed_sum_rmsnorm(tp4): {e}"))?;
                self.fused_mod
                    .p2p_embed_sum_rmsnorm::<Bf16>(
                        &self.stream,
                        &launch_esr,
                        &mut self.scratch.hidden_slots[slot],
                        &ps_bufs[1],
                        peer.pcie_pair_sum_ptrs[1],
                        &self.weights.layers[l_start].input_layernorm,
                        &mut self.scratch.norm_buf,
                        m as u32,
                        h as u32,
                        eps,
                    )
                    .map_err(|e| format!("launch p2p_embed_sum_rmsnorm(tp4): {e}"))?;
            } else if let Some(peer) = self.tp2_peer.as_ref() {
                // Pure P2P embed reduce + layer 0 rmsnorm (zero NCCL -> 100% graph capturable!)
                self.fused_mod
                    .embed_lookup::<Bf16>(
                        &self.stream,
                        &launch_emb,
                        &self.scratch.token_ids,
                        embed,
                        &mut self.scratch.embed_buf,
                        m as u32,
                        h as u32,
                        self.weights.vocab_start as u32,
                        self.weights.vocab_end as u32,
                    )
                    .map_err(|e| format!("launch embed_lookup: {e}"))?;
                if let Some(fence) = self.fence.as_ref().filter(|f| f.active()) {
                    fence.rendezvous(&self.stream)?;
                } else {
                    self.fused_mod
                        .p2p_barrier_2gpu(
                            &self.stream,
                            &launch_p2p_barrier,
                            &mut self.scratch.ar_flag,
                            peer.flag_ptr,
                        )
                        .map_err(|e| format!("embed p2p_barrier: {e}"))?;
                }
                let launch_esr = self
                    .fused_mod
                    .prepare_p2p_embed_sum_rmsnorm::<Bf16>(LaunchConfig1D::new(
                        m as u32,
                        norm_threads,
                        0,
                    ))
                    .map_err(|e| format!("prepare p2p_embed_sum_rmsnorm: {e}"))?;
                self.fused_mod
                    .p2p_embed_sum_rmsnorm::<Bf16>(
                        &self.stream,
                        &launch_esr,
                        &mut self.scratch.hidden_slots[slot],
                        &self.scratch.embed_buf,
                        peer.embed_ptr,
                        &self.weights.layers[l_start].input_layernorm,
                        &mut self.scratch.norm_buf,
                        m as u32,
                        h as u32,
                        eps,
                    )
                    .map_err(|e| format!("launch p2p_embed_sum_rmsnorm: {e}"))?;
            } else {
                self.fused_mod
                    .embed_lookup::<Bf16>(
                        &self.stream,
                        &launch_emb,
                        &self.scratch.token_ids,
                        embed,
                        &mut self.scratch.hidden_slots[slot],
                        m as u32,
                        h as u32,
                        self.weights.vocab_start as u32,
                        self.weights.vocab_end as u32,
                    )
                    .map_err(|e| format!("launch embed_lookup: {e}"))?;
                if let Some(nccl) = self.nccl.as_mut() {
                    unsafe {
                        nccl.all_reduce_raw::<Bf16>(
                            self.scratch.hidden_slots[slot].cu_deviceptr(),
                            self.scratch.hidden_slots[slot].cu_deviceptr(),
                            m * h,
                            NcclRedOp::Sum,
                            &self.stream,
                        )
                        .map_err(|e| format!("embed all_reduce: {e}"))?;
                    }
                }
                if num_local > 0 {
                    let launch_rms = self
                        .fused_mod
                        .prepare_rmsnorm_n::<Bf16>(LaunchConfig1D::new(m as u32, norm_threads, 0))
                        .map_err(|e| format!("prepare rmsnorm_n: {e}"))?;
                    self.fused_mod
                        .rmsnorm_n::<Bf16>(
                            &self.stream,
                            &launch_rms,
                            &self.scratch.hidden_slots[slot],
                            &self.weights.layers[l_start].input_layernorm,
                            &mut self.scratch.norm_buf,
                            m as u32,
                            h as u32,
                            eps,
                        )
                        .map_err(|e| format!("launch rmsnorm_n(0): {e}"))?;
                }
            }
        } else if num_local > 0 {
            let launch_rms = self
                .fused_mod
                .prepare_rmsnorm_n::<Bf16>(LaunchConfig1D::new(m as u32, norm_threads, 0))
                .map_err(|e| format!("prepare rmsnorm_n: {e}"))?;
            self.fused_mod
                .rmsnorm_n::<Bf16>(
                    &self.stream,
                    &launch_rms,
                    &self.scratch.hidden_slots[slot],
                    &self.weights.layers[l_start].input_layernorm,
                    &mut self.scratch.norm_buf,
                    m as u32,
                    h as u32,
                    eps,
                )
                .map_err(|e| format!("launch rmsnorm_n(0): {e}"))?;
        }

        // Pre-prepare common launch configs for the layer loop.
        let launch_qk_rope = self
            .fused_mod
            .prepare_qk_norm_rope_kv_scatter::<Bf16>(LaunchConfig2D::new(
                (m as u32, (n_q_local + n_kv_local) as u32),
                (hd as u32, 1),
                0,
            ))
            .map_err(|e| format!("prepare qk_norm_rope_kv_scatter: {e}"))?;

        let warp_rope = if self.plan.warp_rope && hd==128 {
            Some(self.fused_mod.prepare_warp_qk_norm_rope(LaunchConfig2D::new(
                (m as u32,(n_q_local+n_kv_local).div_ceil(4) as u32),(128,1),0
            )).map_err(|e|format!("prepare warp RoPE: {e}"))?)
        }else{None};

        let group_size = n_q_local / n_kv_local;
        let use_small_m_attn = m < 16 && hd == 128;
        let use_flash_decode = m >= 16 && hd == 128;
        // Pad intermediate decode M (9..127) to multiple of 8 (matches autotuned cuBLASLt plans with zero wasted FLOPs for m=24,40,56).
        let m_gemm = if m > 8 && m < 128 {
            m.next_multiple_of(8).min(self.scratch.max_batch_tokens)
        } else {
            m
        };
        let launch_attn = self
            .fused_mod
            .prepare_batched_gqa_attention::<Bf16>(LaunchConfig2D::new(
                (m as u32, n_kv_local as u32),
                ((group_size * 32) as u32, 1),
                0,
            ))
            .map_err(|e| format!("prepare batched_gqa_attention: {e}"))?;
        let launch_attn_small = self
            .fused_mod
            .prepare_batched_gqa_attention_small_m(LaunchConfig2D::new(
                (m as u32, n_q_local as u32),
                (128, 1),
                0,
            ))
            .map_err(|e| format!("prepare batched_gqa_attention_small_m: {e}"))?;
        let launch_prefetch = self
            .fused_mod
            .prepare_prefetch_gqa_attention(LaunchConfig2D::new(
                (m as u32, n_q_local as u32),
                (128, 1),
                0,
            ))
            .map_err(|e| format!("prepare prefetch_gqa_attention: {e}"))?;

        // The MLP starts after attention on this stream, so its gate/up
        // scratch is free for the two-pass attention reduction.
        let split_kv = if use_small_m_attn && self.plan.split_kv {
            let parts = fused::kv_chunks(
                m, n_q_local, self.kv.max_seq_len, self.scratch.gate_up_buf.len(),
            );
            if parts > 1 {
                let partial = self.fused_mod.prepare_partial_gqa_attention(
                    LaunchConfig2D::new((m as u32, (n_q_local*parts) as u32), (128,1), 0),
                ).map_err(|e| format!("partial attention: {e}"))?;
                let merge = self.fused_mod.prepare_merge_gqa_attention(
                    LaunchConfig2D::new((m as u32, n_q_local as u32), (32,1), 0),
                ).map_err(|e| format!("merge attention: {e}"))?;
                Some((parts as u32, partial, merge))
            } else { None }
        } else { None };

        let launch_add_rms = self
            .fused_mod
            .prepare_add_rmsnorm::<Bf16>(LaunchConfig1D::new(m as u32, norm_threads, 0))
            .map_err(|e| format!("prepare add_rmsnorm: {e}"))?;
        let launch_p2p_add2_rms = self
            .fused_mod
            .prepare_p2p_add2_rmsnorm::<Bf16>(LaunchConfig1D::new(m as u32, norm_threads, 0))
            .map_err(|e| format!("prepare p2p_add2_rmsnorm: {e}"))?;

        let swiglu_units = if (inter_local & 3) == 0 {
            ((m * inter_local) >> 2) as u32
        } else {
            (m * inter_local) as u32
        };
        let launch_swiglu = self
            .fused_mod
            .prepare_swiglu_n::<Bf16>(LaunchConfig1D::new(swiglu_units.div_ceil(256), 256, 0))
            .map_err(|e| format!("prepare swiglu_n: {e}"))?;

        let use_gemv_qkv = (1..=4).contains(&m) && (h & 255) == 0;
        let use_gemv_o = (1..=4).contains(&m) && (q_dim & 255) == 0;
        let use_gemv_gu = (1..=4).contains(&m) && (h & 255) == 0;
        let use_gemv_dn = (1..=4).contains(&m) && (inter_local & 255) == 0;
        let tp_overlap_slices: usize = std::env::var("CHUG_TP_OVERLAP_SLICES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let tp4_dma = std::env::var("CHUG_TP4_DMA").as_deref() == Ok("1");
        let use_nsplit_tp4 = self.placement.tp_size == 4
            && m > 16
            && ((tp4_dma && self.tp4_peer.is_some())
                || (self.nccl.is_some() && tp_overlap_slices > 1))
            && h % tp_overlap_slices == 0
            && ((h / tp_overlap_slices) & 7) == 0;

        // Group prefill tokens into contiguous per-sequence spans for FlashAttention-2.
        let use_flash_prefill = !sample_all_sequential && hd == 128 && m >= 32;
        let mut prefill_spans: Vec<PrefillSpan> = Vec::new();
        if use_flash_prefill {
            let sids = &self.host_meta[slot].seq_ids;
            let poss = &self.host_meta[slot].positions;
            let mut idx = 0usize;
            while idx < m {
                let sid = sids[idx];
                let p0 = poss[idx];
                let mut len = 1usize;
                while idx + len < m
                    && sids[idx + len] == sid
                    && poss[idx + len] == p0 + (len as u32)
                {
                    len += 1;
                }
                prefill_spans.push(PrefillSpan {
                    offset: idx as u32,
                    seq: sid,
                    position: p0,
                    length: len as u32,
                });
                idx += len;
            }
        }

        let do_profile = std::env::var("CHUG_PROFILE").as_deref() == Ok("1")
            && self.placement.tp_rank == 0
            && (step_id == 6 || (m == 32 && step_id >= 10 && step_id <= 12));
        let mut t_qkv = 0.0f64;
        let mut t_qk = 0.0f64;
        let mut t_attn = 0.0f64;
        let mut t_o = 0.0f64;
        let mut t_ar = 0.0f64;
        let mut t_rms = 0.0f64;
        let mut t_gu = 0.0f64;
        let mut t_swi = 0.0f64;
        let mut t_dn = 0.0f64;
        let sync_t = |s: &CudaStream, enabled: bool| -> std::time::Instant {
            if enabled {
                let _ = s.synchronize();
            }
            std::time::Instant::now()
        };

        // Keep the captured TP2 decode graph and the TP4 small-M path intact.
        let schedule = *self.tiles.read().map_err(|_| "tile schedule poisoned")?;
        let tile = schedule.rows;
        let overlap_tiles = schedule.overlap;
        let net_rows = if !sample_all_sequential && h % 2 == 0 {
            self.link
                .as_ref()
                .map(|v| v.read().unwrap().rows)
                .unwrap_or(0)
        } else {
            0
        };
        let layer_mode = self.boundary.layer();
        // Two receiving buffers alternate across the intervening rank fence.
        // A fast rank cannot overwrite a tile still being consumed by its peer.
        let mirror = if self.boundary == Boundary::CutPeer {
            let pair = self
                .scratch
                .pair_sum_bufs
                .as_ref()
                .ok_or("missing CUTLASS mirror")?;
            Some([pair[0].cu_deviceptr(), pair[1].cu_deviceptr()])
        } else {
            None
        };
        let reduced = self.boundary == Boundary::LayerStream;
        let tiled = !layer_mode
            && tile > 0
            && (!schedule.decode_only || sample_all_sequential)
            && m > tile
            && !do_profile
            && ((self.tp2_peer.is_some() && !sample_all_sequential && h % 8 == 0)
                || (self.placement.tp_size == 4 && self.nccl.is_some() && m > 16));

        let interleaved = (self.plan.groups > 1 || self.plan.dual_from != 0)
            && (sample_all_sequential || use_flash_prefill)
            && self.interleave(slot, m, l_start..l_end, &prefill_spans)?;
        let first_layer = if interleaved { l_end } else { l_start };
        for l in first_layer..l_end {
            // The last TP2 residual has no following layer norm.
            let tiled_down = tiled && (self.tp2_peer.is_none() || l + 1 < l_end);
            // 1. QKV GEMM: [m, h] @ [qkv_dim, h]^T -> [m, qkv_dim]
            let ts = sync_t(&self.stream, do_profile);
            if use_gemv_qkv {
                unsafe {
                    self.cuda_lib
                        .bf16_gemv_small_m(
                            &self.stream,
                            self.scratch.norm_buf.cu_deviceptr(),
                            self.weights.layers[l].qkv_weight.cu_deviceptr(),
                            self.scratch.qkv_buf.cu_deviceptr(),
                            m,
                            qkv_dim,
                            h,
                        )
                        .map_err(|e| format!("layer {l} qkv gemv: {e}"))?;
                }
            } else {
                unsafe {
                    self.cublas
                        .linear_raw::<Bf16>(
                            &self.stream,
                            self.scratch.norm_buf.cu_deviceptr(),
                            self.weights.layers[l].qkv_weight.cu_deviceptr(),
                            self.scratch.qkv_buf.cu_deviceptr(),
                            m_gemm,
                            qkv_dim,
                            h,
                            1.0,
                            0.0,
                        )
                        .map_err(|e| format!("layer {l} qkv gemm: {e}"))?;
                }
            }
            if do_profile {
                let _ = self.stream.synchronize();
                t_qkv += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 2. Fused QK-Norm + NeoX RoPE + KV-cache scatter
            let ts = sync_t(&self.stream, do_profile);
            if let Some(launch)=&warp_rope {
                self.fused_mod
                    .warp_qk_norm_rope(
                        &self.stream,
                        launch,
                        &self.scratch.qkv_buf,
                        &self.weights.layers[l].q_norm,
                        &self.weights.layers[l].k_norm,
                        &self.scratch.positions,
                        &self.scratch.seq_ids,
                        &mut self.scratch.q_buf,
                        &mut self.kv.k[l],
                        &mut self.kv.v[l],
                        m as u32,
                        n_q_local as u32,
                        n_kv_local as u32,
                        hd as u32,
                        self.kv.seq_stride as u32,
                        u32::from(self.weights.layers[l].has_qk_norm),
                        eps,
                        theta,
                    )
                    .map_err(|e| format!("layer {l} qk_norm_rope_kv_scatter: {e}"))?;
            }else{
                self.fused_mod
                    .qk_norm_rope_kv_scatter::<Bf16>(
                        &self.stream,
                        &launch_qk_rope,
                        &self.scratch.qkv_buf,
                        &self.weights.layers[l].q_norm,
                        &self.weights.layers[l].k_norm,
                        &self.scratch.positions,
                        &self.scratch.seq_ids,
                        &mut self.scratch.q_buf,
                        &mut self.kv.k[l],
                        &mut self.kv.v[l],
                        m as u32,
                        n_q_local as u32,
                        n_kv_local as u32,
                        hd as u32,
                        self.kv.seq_stride as u32,
                        u32::from(self.weights.layers[l].has_qk_norm),
                        eps,
                        theta,
                    )
                    .map_err(|e| format!("layer {l} qk_norm_rope_kv_scatter: {e}"))?;
            }
            if do_profile {
                let _ = self.stream.synchronize();
                t_qk += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 3. Batched GQA attention (FlashAttention-2 mma.sync for prefill; GQA shared-KV / Split-KV for decode)
            let ts = sync_t(&self.stream, do_profile);
            if use_flash_prefill && self.plan.packed && prefill_spans.len() > 1 {
                unsafe {
                    self.cuda_lib.packed_prefill(
                        &self.stream,
                        self.scratch.q_buf.cu_deviceptr(),
                        self.kv.k[l].cu_deviceptr(),
                        self.kv.v[l].cu_deviceptr(),
                        self.scratch.attn_out_buf.cu_deviceptr(),
                        &prefill_spans,
                        self.scratch.positions.cu_deviceptr(),
                        self.scratch.seq_ids.cu_deviceptr(),
                        self.plan.hybrid,
                        self.plan.decode_parts,
                        n_q_local,
                        n_kv_local,
                        self.kv.seq_stride,
                        attn_scale,
                    ).map_err(|e| format!("layer {l} packed prefill: {e}"))?;
                }
            } else if use_flash_prefill {
                for span in &prefill_spans {
                    let (tok_off, seq_id, q_pos0, span_len) = (
                        span.offset as usize, span.seq, span.position, span.length as usize,
                    );
                    let kv_len = (q_pos0 as usize) + span_len;
                    unsafe {
                        self.cuda_lib
                            .flash_attn_prefill_bf16_hd128(
                                &self.stream,
                                self.scratch.q_buf.cu_deviceptr(),
                                self.kv.k[l].cu_deviceptr(),
                                self.kv.v[l].cu_deviceptr(),
                                self.scratch.attn_out_buf.cu_deviceptr(),
                                tok_off,
                                q_pos0,
                                span_len,
                                kv_len,
                                seq_id,
                                n_q_local,
                                n_kv_local,
                                self.kv.seq_stride,
                                attn_scale,
                            )
                            .map_err(|e| format!("layer {l} flash_attn_prefill: {e}"))?;
                    }
                }
            } else if use_flash_decode {
                unsafe {
                    self.cuda_lib
                        .flash_decode_gqa_bf16_hd128(
                            &self.stream,
                            self.scratch.q_buf.cu_deviceptr(),
                            self.kv.k[l].cu_deviceptr(),
                            self.kv.v[l].cu_deviceptr(),
                            self.scratch.positions.cu_deviceptr(),
                            self.scratch.seq_ids.cu_deviceptr(),
                            self.scratch.attn_out_buf.cu_deviceptr(),
                            m,
                            n_q_local,
                            n_kv_local,
                            self.kv.seq_stride,
                            attn_scale,
                            self.plan.decode_parts,
                        )
                        .map_err(|e| format!("layer {l} flash_decode_gqa: {e}"))?;
                }
            } else if let Some((parts,partial,merge)) = &split_kv {
                self.fused_mod.partial_gqa_attention(
                    &self.stream, partial, &self.scratch.q_buf, &self.kv.k[l], &self.kv.v[l],
                    &self.scratch.positions, &self.scratch.seq_ids, &mut self.scratch.gate_up_buf,
                    m as u32, n_q_local as u32, n_kv_local as u32, hd as u32,
                    self.kv.seq_stride as u32, attn_scale, *parts,
                ).map_err(|e| format!("layer {l} partial attention: {e}"))?;
                self.fused_mod.merge_gqa_attention(
                    &self.stream, merge, &self.scratch.gate_up_buf, &self.scratch.positions,
                    &mut self.scratch.attn_out_buf, m as u32, n_q_local as u32, *parts,
                ).map_err(|e| format!("layer {l} merge attention: {e}"))?;
            } else if use_small_m_attn && self.plan.prefetch_kv {
                self.fused_mod
                    .prefetch_gqa_attention(
                        &self.stream,
                        &launch_prefetch,
                        &self.scratch.q_buf,
                        &self.kv.k[l],
                        &self.kv.v[l],
                        &self.scratch.positions,
                        &self.scratch.seq_ids,
                        &mut self.scratch.attn_out_buf,
                        m as u32,
                        n_q_local as u32,
                        n_kv_local as u32,
                        hd as u32,
                        self.kv.seq_stride as u32,
                        attn_scale,
                    )
                    .map_err(|e| format!("layer {l} prefetch_gqa_attention: {e}"))?;
            } else if use_small_m_attn {
                self.fused_mod
                    .batched_gqa_attention_small_m(
                        &self.stream,
                        &launch_attn_small,
                        &self.scratch.q_buf,
                        &self.kv.k[l],
                        &self.kv.v[l],
                        &self.scratch.positions,
                        &self.scratch.seq_ids,
                        &mut self.scratch.attn_out_buf,
                        m as u32,
                        n_q_local as u32,
                        n_kv_local as u32,
                        hd as u32,
                        self.kv.seq_stride as u32,
                        attn_scale,
                    )
                    .map_err(|e| format!("layer {l} batched_gqa_attention_small_m: {e}"))?;
            } else {
                self.fused_mod
                    .batched_gqa_attention::<Bf16>(
                        &self.stream,
                        &launch_attn,
                        &self.scratch.q_buf,
                        &self.kv.k[l],
                        &self.kv.v[l],
                        &self.scratch.positions,
                        &self.scratch.seq_ids,
                        &mut self.scratch.attn_out_buf,
                        m as u32,
                        n_q_local as u32,
                        n_kv_local as u32,
                        hd as u32,
                        self.kv.seq_stride as u32,
                        attn_scale,
                    )
                    .map_err(|e| format!("layer {l} batched_gqa_attention: {e}"))?;
            }
            if do_profile {
                let _ = self.stream.synchronize();
                t_attn += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 4. O projection -> proj_out_bufs[0]
            let ts = sync_t(&self.stream, do_profile);
            if use_nsplit_tp4 {
                self.project_nsplit_allreduce_rmsnorm(l, slot, m, m_gemm, tp_overlap_slices, false)?;
            } else if layer_mode {
                self.layer_project(l, slot, m, false)?;
            } else if tiled {
                self.project_tiles(l, slot, m, tile, false, overlap_tiles)?;
            } else if use_gemv_o {
                unsafe {
                    self.cuda_lib
                        .bf16_gemv_small_m(
                            &self.stream,
                            self.scratch.attn_out_buf.cu_deviceptr(),
                            self.weights.layers[l].o_proj.cu_deviceptr(),
                            self.scratch.proj_out_bufs[0].cu_deviceptr(),
                            m,
                            h,
                            q_dim,
                        )
                        .map_err(|e| format!("layer {l} o_proj gemv: {e}"))?;
                }
            } else {
                unsafe {
                    self.cublas
                        .linear_raw::<Bf16>(
                            &self.stream,
                            self.scratch.attn_out_buf.cu_deviceptr(),
                            self.weights.layers[l].o_proj.cu_deviceptr(),
                            self.scratch.proj_out_bufs[0].cu_deviceptr(),
                            m_gemm,
                            h,
                            q_dim,
                            1.0,
                            0.0,
                        )
                        .map_err(|e| format!("layer {l} o_proj gemm: {e}"))?;
                }
            }
            if do_profile {
                let _ = self.stream.synchronize();
                t_o += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 5+6. TP AllReduce + Residual Add + post_attention_layernorm
            if use_nsplit_tp4 {
                // project_nsplit_allreduce_rmsnorm already overlapped AllReduce + updated hidden and norm_buf.
            } else if tiled && self.tp2_peer.is_some() {
                // project_tiles already updated hidden and norm_buf.
            } else if let Some(peer) = self.tp4_peer.as_ref().filter(|_| m <= 16) {
                let ps_bufs = self
                    .scratch
                    .pair_sum_bufs
                    .as_ref()
                    .ok_or("missing pair_sum_bufs for tp4")?;
                let ts = sync_t(&self.stream, do_profile);
                let other = self.small_pair_sum(peer,m,0)?;
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                unsafe {
                    self.cuda_lib
                        .p2p_add2_rmsnorm_vec8(
                            &self.stream,
                            self.scratch.hidden_slots[slot].cu_deviceptr(),
                            ps_bufs[0].cu_deviceptr(),
                            other,
                            self.weights.layers[l]
                                .post_attention_layernorm
                                .cu_deviceptr(),
                            self.scratch.norm_buf.cu_deviceptr(),
                            m,
                            h,
                            eps,
                        )
                        .map_err(|e| format!("layer {l} tp4 p2p_add2_rmsnorm_vec8(post): {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            } else if let Some(peer) = self.tp2_peer.as_ref() {
                let ts = sync_t(&self.stream, do_profile);
                if let Some(fence) = self.fence.as_ref().filter(|f| f.active()) {
                    fence.rendezvous(&self.stream)?;
                } else {
                    self.fused_mod
                        .p2p_barrier_2gpu(
                            &self.stream,
                            &launch_p2p_barrier,
                            &mut self.scratch.ar_flag,
                            peer.flag_ptr,
                        )
                        .map_err(|e| format!("layer {l} p2p_barrier(attn): {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                if (h & 7) == 0 {
                    unsafe {
                        self.cuda_lib
                            .p2p_add2_rmsnorm_vec8(
                                &self.stream,
                                self.scratch.hidden_slots[slot].cu_deviceptr(),
                                if reduced {
                                    self.scratch.gate_up_buf.cu_deviceptr()
                                } else {
                                    self.scratch.proj_out_bufs[0].cu_deviceptr()
                                },
                                if reduced {
                                    0
                                } else {
                                    mirror.unwrap_or(peer.proj_out_ptrs)[0]
                                },
                                self.weights.layers[l]
                                    .post_attention_layernorm
                                    .cu_deviceptr(),
                                self.scratch.norm_buf.cu_deviceptr(),
                                m,
                                h,
                                eps,
                            )
                            .map_err(|e| format!("layer {l} p2p_add2_rmsnorm_vec8(post): {e}"))?;
                    }
                } else {
                    self.fused_mod
                        .p2p_add2_rmsnorm::<Bf16>(
                            &self.stream,
                            &launch_p2p_add2_rms,
                            &mut self.scratch.hidden_slots[slot],
                            &self.scratch.proj_out_bufs[0],
                            peer.proj_out_ptrs[0],
                            &self.weights.layers[l].post_attention_layernorm,
                            &mut self.scratch.norm_buf,
                            m as u32,
                            h as u32,
                            eps,
                        )
                        .map_err(|e| format!("layer {l} p2p_add2_rmsnorm(post): {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            } else {
                let ts = sync_t(&self.stream, do_profile);
                if self.plan.tree4 {
                    self.tree_reduce(m, 0)?;
                } else if let Some(nccl) = self.nccl.as_mut().filter(|_| !tiled) {
                    unsafe {
                        nccl.all_reduce_raw::<Bf16>(
                            self.scratch.proj_out_bufs[0].cu_deviceptr(),
                            self.scratch.proj_out_bufs[0].cu_deviceptr(),
                            m * h,
                            NcclRedOp::Sum,
                            &self.stream,
                        )
                        .map_err(|e| format!("layer {l} attn all_reduce: {e}"))?;
                    }
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                self.fused_mod
                    .add_rmsnorm::<Bf16>(
                        &self.stream,
                        &launch_add_rms,
                        &mut self.scratch.hidden_slots[slot],
                        &self.scratch.proj_out_bufs[0],
                        &self.weights.layers[l].post_attention_layernorm,
                        &mut self.scratch.norm_buf,
                        m as u32,
                        h as u32,
                        eps,
                    )
                    .map_err(|e| format!("layer {l} add_rmsnorm(post): {e}"))?;
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            }

            // 7. Gate+Up GEMM: [m, h] @ [2*inter_local, h]^T -> [m, 2*inter_local]
            let ts = sync_t(&self.stream, do_profile);
            if use_gemv_gu {
                unsafe {
                    self.cuda_lib
                        .bf16_gemv_small_m(
                            &self.stream,
                            self.scratch.norm_buf.cu_deviceptr(),
                            self.weights.layers[l].gate_up_weight.cu_deviceptr(),
                            self.scratch.gate_up_buf.cu_deviceptr(),
                            m,
                            2 * inter_local,
                            h,
                        )
                        .map_err(|e| format!("layer {l} gate_up gemv: {e}"))?;
                }
            } else {
                unsafe {
                    self.cublas
                        .linear_raw::<Bf16>(
                            &self.stream,
                            self.scratch.norm_buf.cu_deviceptr(),
                            self.weights.layers[l].gate_up_weight.cu_deviceptr(),
                            self.scratch.gate_up_buf.cu_deviceptr(),
                            m_gemm,
                            2 * inter_local,
                            h,
                            1.0,
                            0.0,
                        )
                        .map_err(|e| format!("layer {l} gate_up gemm: {e}"))?;
                }
            }
            if do_profile {
                let _ = self.stream.synchronize();
                t_gu += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 8. SwiGLU
            let ts = sync_t(&self.stream, do_profile);
            self.fused_mod
                .swiglu_n::<Bf16>(
                    &self.stream,
                    &launch_swiglu,
                    &self.scratch.gate_up_buf,
                    &mut self.scratch.swiglu_buf,
                    m as u32,
                    inter_local as u32,
                )
                .map_err(|e| format!("layer {l} swiglu: {e}"))?;
            if do_profile {
                let _ = self.stream.synchronize();
                t_swi += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 9. Down projection -> proj_out_bufs[1]
            let ts = sync_t(&self.stream, do_profile);
            let boundary = !layer_mode && l + 1 == l_end && self.boundary != Boundary::Dma;
            let custom = boundary && matches!(self.boundary, Boundary::Local | Boundary::Stream);
            let emit = boundary && self.boundary == Boundary::Stream;
            let args = if boundary {
                let next = self.next_peer.as_ref().unwrap();
                let mut a = crate::kernels::cuda_ffi::BoundaryArgs {
                    x: self.scratch.swiglu_buf.cu_deviceptr(),
                    w: self.weights.layers[l].down_proj.cu_deviceptr(),
                    residual: self.scratch.hidden_slots[slot].cu_deviceptr(),
                    partial: self.scratch.proj_out_bufs[1].cu_deviceptr(),
                    out: next.hidden_slot_ptrs[slot],
                    m: m as i32,
                    n: h as i32,
                    k: inter_local as i32,
                    ..Default::default()
                };
                if let Some(peer) = self.tp2_peer.as_ref() {
                    let (src, dst) = next.sibling.as_ref().unwrap();
                    a.peer_partial = peer.proj_out_ptrs[1];
                    a.peer_residual = src[slot];
                    a.peer_out = dst[slot];
                    a.arrivals = if self.placement.tp_rank == 0 {
                        self.scratch.ar_flag.cu_deviceptr()
                    } else {
                        peer.flag_ptr
                    } + 16;
                }
                a
            } else {
                Default::default()
            };
            if use_nsplit_tp4 {
                self.project_nsplit_allreduce_rmsnorm(l, slot, m, m_gemm, tp_overlap_slices, true)?;
            } else if layer_mode {
                self.layer_project(l, slot, m, true)?;
            } else if custom {
                let mode = if emit {
                    self.placement.tp_size as i32
                } else {
                    0
                };
                unsafe {
                    self.cuda_lib.boundary(&self.stream, args, mode)?;
                }
            } else if tiled_down {
                self.project_tiles(l, slot, m, tile, true, overlap_tiles)?;
            } else if use_gemv_dn {
                unsafe {
                    self.cuda_lib
                        .bf16_gemv_small_m(
                            &self.stream,
                            self.scratch.swiglu_buf.cu_deviceptr(),
                            self.weights.layers[l].down_proj.cu_deviceptr(),
                            self.scratch.proj_out_bufs[1].cu_deviceptr(),
                            m,
                            h,
                            inter_local,
                        )
                        .map_err(|e| format!("layer {l} down_proj gemv: {e}"))?;
                }
            } else {
                unsafe {
                    self.cublas
                        .linear_raw::<Bf16>(
                            &self.stream,
                            self.scratch.swiglu_buf.cu_deviceptr(),
                            self.weights.layers[l].down_proj.cu_deviceptr(),
                            self.scratch.proj_out_bufs[1].cu_deviceptr(),
                            m_gemm,
                            h,
                            inter_local,
                            1.0,
                            0.0,
                        )
                        .map_err(|e| format!("layer {l} down_proj gemm: {e}"))?;
                }
            }
            if do_profile {
                let _ = self.stream.synchronize();
                t_dn += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 10+11. TP AllReduce + Residual Add (fused with next layer's input_layernorm)
            if use_nsplit_tp4 {
                // project_nsplit_allreduce_rmsnorm already overlapped AllReduce + updated hidden and norm_buf.
            } else if emit || (boundary && self.boundary == Boundary::Push) {
                // Last-arriving CTAs may have written either rank's output.
                // Neither receiver can consume its slot until both ranks finish.
                if let Some(peer) = self.tp2_peer.as_ref() {
                    if let Some(fence) = self.fence.as_ref().filter(|f| f.active()) {
                        fence.rendezvous(&self.stream)?;
                    } else {
                        self.fused_mod
                            .p2p_barrier_2gpu(
                                &self.stream,
                                &launch_p2p_barrier,
                                &mut self.scratch.ar_flag,
                                peer.flag_ptr,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                }
                if !emit {
                    unsafe {
                        self.cuda_lib.boundary(&self.stream, args, 3)?;
                    }
                }
            } else if tiled_down && self.tp2_peer.is_some() {
                // project_tiles already updated hidden and norm_buf.
            } else if let Some(peer) = self.tp4_peer.as_ref().filter(|_| m <= 16) {
                let ps_bufs = self
                    .scratch
                    .pair_sum_bufs
                    .as_ref()
                    .ok_or("missing pair_sum_bufs for tp4")?;
                let ts = sync_t(&self.stream, do_profile);
                let other = self.small_pair_sum(peer,m,1)?;
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                if l + 1 < l_end {
                    unsafe {
                        self.cuda_lib
                            .p2p_add2_rmsnorm_vec8(
                                &self.stream,
                                self.scratch.hidden_slots[slot].cu_deviceptr(),
                                ps_bufs[1].cu_deviceptr(),
                                other,
                                self.weights.layers[l + 1].input_layernorm.cu_deviceptr(),
                                self.scratch.norm_buf.cu_deviceptr(),
                                m,
                                h,
                                eps,
                            )
                            .map_err(|e| {
                                format!("layer {l} tp4 p2p_add2_rmsnorm_vec8(next): {e}")
                            })?;
                    }
                } else {
                    let n_elems = (m * h) as u32;
                    let launch_add2 = self
                        .fused_mod
                        .prepare_p2p_add2_inplace_n::<Bf16>(LaunchConfig1D::new(
                            n_elems.div_ceil(256),
                            256,
                            0,
                        ))
                        .map_err(|e| format!("prepare p2p_add2_inplace_n(tp4): {e}"))?;
                    self.fused_mod
                        .p2p_add2_inplace_n::<Bf16>(
                            &self.stream,
                            &launch_add2,
                            &mut self.scratch.hidden_slots[slot],
                            &ps_bufs[1],
                            other,
                            n_elems,
                        )
                        .map_err(|e| format!("layer {l} tp4 p2p_add2_inplace_n: {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            } else if let Some(peer) = self.tp2_peer.as_ref() {
                let ts = sync_t(&self.stream, do_profile);
                if let Some(fence) = self.fence.as_ref().filter(|f| f.active()) {
                    fence.rendezvous(&self.stream)?;
                } else {
                    self.fused_mod
                        .p2p_barrier_2gpu(
                            &self.stream,
                            &launch_p2p_barrier,
                            &mut self.scratch.ar_flag,
                            peer.flag_ptr,
                        )
                        .map_err(|e| format!("layer {l} p2p_barrier(mlp): {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                if l + 1 < l_end {
                    if (h & 7) == 0 {
                        unsafe {
                            self.cuda_lib
                                .p2p_add2_rmsnorm_vec8(
                                    &self.stream,
                                    self.scratch.hidden_slots[slot].cu_deviceptr(),
                                    if reduced {
                                        self.scratch.gate_up_buf.cu_deviceptr()
                                    } else {
                                        self.scratch.proj_out_bufs[1].cu_deviceptr()
                                    },
                                    if reduced {
                                        0
                                    } else {
                                        mirror.unwrap_or(peer.proj_out_ptrs)[1]
                                    },
                                    self.weights.layers[l + 1].input_layernorm.cu_deviceptr(),
                                    self.scratch.norm_buf.cu_deviceptr(),
                                    m,
                                    h,
                                    eps,
                                )
                                .map_err(|e| {
                                    format!("layer {l} p2p_add2_rmsnorm_vec8(next): {e}")
                                })?;
                        }
                    } else {
                        self.fused_mod
                            .p2p_add2_rmsnorm::<Bf16>(
                                &self.stream,
                                &launch_p2p_add2_rms,
                                &mut self.scratch.hidden_slots[slot],
                                &self.scratch.proj_out_bufs[1],
                                peer.proj_out_ptrs[1],
                                &self.weights.layers[l + 1].input_layernorm,
                                &mut self.scratch.norm_buf,
                                m as u32,
                                h as u32,
                                eps,
                            )
                            .map_err(|e| format!("layer {l} p2p_add2_rmsnorm(next): {e}"))?;
                    }
                } else if net_rows > 0 && net_rows < m {
                    // Keep the final GEMM intact. Release its residual rows
                    // independently for the network copy engine.
                    for start in (0..m).step_by(net_rows) {
                        let offset = (2 * start * h) as u64;
                        let hidden = self.scratch.hidden_slots[slot].cu_deviceptr() + offset;
                        let args = crate::kernels::cuda_ffi::BoundaryArgs {
                            residual: hidden,
                            out: hidden,
                            partial: self.scratch.proj_out_bufs[1].cu_deviceptr() + offset,
                            peer_partial: peer.proj_out_ptrs[1] + offset,
                            m: net_rows.min(m - start) as i32,
                            n: h as i32,
                            ..Default::default()
                        };
                        unsafe {
                            self.cuda_lib.boundary(&self.stream, args, 3)?;
                        }
                        self.tile_events
                            .push(self.stream.record_event(None).map_err(|e| e.to_string())?);
                    }
                } else if !reduced {
                    let n_elems = (m * h) as u32;
                    let launch_add2 = self
                        .fused_mod
                        .prepare_p2p_add2_inplace_n::<Bf16>(LaunchConfig1D::new(
                            n_elems.div_ceil(256),
                            256,
                            0,
                        ))
                        .map_err(|e| format!("prepare p2p_add2_inplace_n: {e}"))?;
                    self.fused_mod
                        .p2p_add2_inplace_n::<Bf16>(
                            &self.stream,
                            &launch_add2,
                            &mut self.scratch.hidden_slots[slot],
                            &self.scratch.proj_out_bufs[1],
                            mirror.unwrap_or(peer.proj_out_ptrs)[1],
                            n_elems,
                        )
                        .map_err(|e| format!("layer {l} p2p_add2_inplace_n: {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            } else {
                let ts = sync_t(&self.stream, do_profile);
                if self.plan.tree4 {
                    self.tree_reduce(m, 1)?;
                } else if let Some(nccl) = self.nccl.as_mut().filter(|_| !tiled_down) {
                    unsafe {
                        nccl.all_reduce_raw::<Bf16>(
                            self.scratch.proj_out_bufs[1].cu_deviceptr(),
                            self.scratch.proj_out_bufs[1].cu_deviceptr(),
                            m * h,
                            NcclRedOp::Sum,
                            &self.stream,
                        )
                        .map_err(|e| format!("layer {l} mlp all_reduce: {e}"))?;
                    }
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                if l + 1 < l_end {
                    self.fused_mod
                        .add_rmsnorm::<Bf16>(
                            &self.stream,
                            &launch_add_rms,
                            &mut self.scratch.hidden_slots[slot],
                            &self.scratch.proj_out_bufs[1],
                            &self.weights.layers[l + 1].input_layernorm,
                            &mut self.scratch.norm_buf,
                            m as u32,
                            h as u32,
                            eps,
                        )
                        .map_err(|e| format!("layer {l} add_rmsnorm(next): {e}"))?;
                } else {
                    let n_elems = (m * h) as u32;
                    let launch_add = self
                        .fused_mod
                        .prepare_add_inplace_n::<Bf16>(LaunchConfig1D::new(
                            n_elems.div_ceil(256),
                            256,
                            0,
                        ))
                        .map_err(|e| format!("prepare add_inplace_n: {e}"))?;
                    self.fused_mod
                        .add_inplace_n::<Bf16>(
                            &self.stream,
                            &launch_add,
                            &mut self.scratch.hidden_slots[slot],
                            &self.scratch.proj_out_bufs[1],
                            n_elems,
                        )
                        .map_err(|e| format!("layer {l} add_inplace_n: {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }
        if do_profile {
            let tot = t_qkv + t_qk + t_attn + t_o + t_ar + t_rms + t_gu + t_swi + t_dn;
            eprintln!(
                "[profile stage={} m={m}] total={tot:.2}ms | qkv={t_qkv:.2} qk={t_qk:.2} attn={t_attn:.2} o={t_o:.2} ar={t_ar:.2} rms={t_rms:.2} gu={t_gu:.2} swi={t_swi:.2} dn={t_dn:.2}",
                self.placement.pp_rank
            );
        }

        // Final norm + lm_head + argmax (only on final virtual stage of last physical stage).
        if is_last_vstage {
            let n_sample = self.host_meta[slot].sample_indices.len();
            if n_sample > 0 {
                let final_norm = self
                    .weights
                    .final_norm
                    .as_ref()
                    .ok_or("missing final_norm on last stage")?;
                let lm_head = self
                    .weights
                    .lm_head
                    .as_ref()
                    .ok_or("missing lm_head on last stage")?;
                let logits_buf = self
                    .scratch
                    .logits_buf
                    .as_mut()
                    .ok_or("missing logits_buf on last stage")?;
                let argmax_vals = self
                    .scratch
                    .argmax_vals
                    .as_mut()
                    .ok_or("missing argmax_vals on last stage")?;
                let argmax_ids = self
                    .scratch
                    .argmax_ids
                    .as_mut()
                    .ok_or("missing argmax_ids on last stage")?;

                let launch_rms = self
                    .fused_mod
                    .prepare_rmsnorm_n::<Bf16>(LaunchConfig1D::new(
                        n_sample as u32,
                        norm_threads,
                        0,
                    ))
                    .map_err(|e| format!("prepare final rmsnorm: {e}"))?;

                if sample_all_sequential && n_sample == m {
                    self.fused_mod
                        .rmsnorm_n::<Bf16>(
                            &self.stream,
                            &launch_rms,
                            &self.scratch.hidden_slots[slot],
                            final_norm,
                            &mut self.scratch.norm_buf,
                            n_sample as u32,
                            h as u32,
                            eps,
                        )
                        .map_err(|e| format!("launch final rmsnorm: {e}"))?;
                } else {
                    if !self.ring {
                        unsafe {
                            memcpy_htod_prefix(
                                self.scratch.sample_indices.cu_deviceptr(),
                                &self.host_meta[slot].sample_indices,
                                &self.stream,
                                false,
                            )
                            .map_err(|e| format!("htod sample_indices: {e}"))?;
                        }
                    }
                    let launch_gather = self
                        .fused_mod
                        .prepare_gather_rows::<Bf16>(LaunchConfig1D::new(n_sample as u32, 256, 0))
                        .map_err(|e| format!("prepare gather_rows: {e}"))?;
                    self.fused_mod
                        .gather_rows::<Bf16>(
                            &self.stream,
                            &launch_gather,
                            &self.scratch.hidden_slots[slot],
                            &self.scratch.sample_indices,
                            &mut self.scratch.sample_hidden,
                            n_sample as u32,
                            h as u32,
                        )
                        .map_err(|e| format!("launch gather_rows: {e}"))?;
                    self.fused_mod
                        .rmsnorm_n::<Bf16>(
                            &self.stream,
                            &launch_rms,
                            &self.scratch.sample_hidden,
                            final_norm,
                            &mut self.scratch.norm_buf,
                            n_sample as u32,
                            h as u32,
                            eps,
                        )
                        .map_err(|e| format!("launch final rmsnorm(gathered): {e}"))?;
                }

                // The helper uses a second CUDA context. Enqueue both
                // projections outside the single-device compute graph.
                if self.plan.split_head {
                    return Ok(());
                }
                let vocab_shard = self.weights.vocab_end - self.weights.vocab_start;
                if lm_head.len()!=vocab_shard*h {
                    return Err("local projection requires the full rank vocabulary".into());
                }
                // A paired step still runs each logical chunk's original
                // vocab projection. This preserves the GEMV/GEMM decision
                // and the reduction order for small numbers of sampled rows.
                let split = self.host_meta[slot].sample_indices
                    .partition_point(|&i| (i as usize) < self.plan.split);
                for (start, count) in [(0, split), (split, n_sample - split)] {
                    if count == 0 { continue; }
                    if (1..=4).contains(&count) && (h & 255) == 0 {
                        unsafe {
                            self.cuda_lib
                                .bf16_gemv_small_m(
                                    &self.stream,
                                    self.scratch.norm_buf.cu_deviceptr() + (start * h * 2) as u64,
                                    lm_head.cu_deviceptr(),
                                    logits_buf.cu_deviceptr() + (start * vocab_shard * 2) as u64,
                                    count,
                                    vocab_shard,
                                    h,
                                )
                                .map_err(|e| format!("lm_head gemv: {e}"))?;
                        }
                    } else {
                        let lm_m = if sample_all_sequential && count == m {
                            m_gemm.min(self.scratch.max_sample_seqs)
                        } else {
                            count
                        };
                        unsafe {
                            self.cublas
                                .linear_raw::<Bf16>(
                                    &self.stream,
                                    self.scratch.norm_buf.cu_deviceptr() + (start * h * 2) as u64,
                                    lm_head.cu_deviceptr(),
                                    logits_buf.cu_deviceptr() + (start * vocab_shard * 2) as u64,
                                    lm_m,
                                    vocab_shard,
                                    h,
                                    1.0,
                                    0.0,
                                )
                                .map_err(|e| format!("lm_head gemm: {e}"))?;
                        }
                    }
                }

                let launch_argmax = self
                    .fused_mod
                    .prepare_argmax_rows::<Bf16>(LaunchConfig1D::new(n_sample as u32, 256, 0))
                    .map_err(|e| format!("prepare argmax_rows: {e}"))?;
                self.fused_mod
                    .argmax_rows::<Bf16>(
                        &self.stream,
                        &launch_argmax,
                        logits_buf,
                        argmax_vals,
                        argmax_ids,
                        n_sample as u32,
                        vocab_shard as u32,
                        self.weights.vocab_start as u32,
                    )
                    .map_err(|e| format!("launch argmax_rows: {e}"))?;
            }
        }

        Ok(())
    }

    fn finish_stage_after_compute(
        &mut self,
        slot: usize,
        step_id: usize,
        m: usize,
        sample_all_sequential: bool,
        overlap: bool,
        v_stage: usize,
    ) -> Result<(), String> {
        if self.plan.split_head && self.placement.is_last_stage
            && v_stage + 1 >= self.placement.v_stages()
        {
            self.project_split(self.host_meta[slot].sample_indices.len(), sample_all_sequential)?;
        }
        if let Some(trace) = &mut self.trace {
            trace.mark(&self.stream, step_id, m, "compute_end")?;
        }
        let is_final_vstage =
            self.placement.is_last_stage && v_stage + 1 >= self.placement.v_stages();
        let next_v_stage = if self.placement.is_last_stage {
            v_stage + 1
        } else {
            v_stage
        };
        let metadata = || MicrobatchMeta {
            slot,
            step_id,
            n_tokens: m,
            token_ids: Vec::new(),
            positions: self.host_meta[slot].positions.clone(),
            seq_ids: self.host_meta[slot].seq_ids.clone(),
            sample_indices: self.host_meta[slot].sample_indices.clone(),
            sample_all_sequential,
            overlap,
            ring: self.ring,
            boundary: self.boundary,
            plan: self.plan,
            v_stage: next_v_stage,
        };
        if let Some(tx) = &self.net {
            let ready_event = self.stream.record_event(None).map_err(|e| e.to_string())?;
            return tx
                .send(StageHandoff {
                    meta: metadata(),
                    ready_event,
                    tiles: std::mem::take(&mut self.tile_events),
                })
                .map_err(|_| "transport closed".into());
        }
        if !is_final_vstage {
            let peer = self
                .next_peer
                .as_ref()
                .ok_or("missing next_peer for non-final virtual stage")?;
            let ready_event = if matches!(self.boundary, Boundary::Push | Boundary::Stream) {
                self.stream.record_event(None).map_err(|e| e.to_string())?
            } else {
                let num_bytes = m * self.cfg.hidden_size * std::mem::size_of::<Bf16>();
                // Only the hidden slot crosses streams. The coordinator holds it until
                // every final-stage rank acknowledges this step, so the next slot can
                // reuse compute scratch immediately without overwriting the DMA source.
                let transfer = if let Some(copy) = self.copy_stream.as_ref().filter(|_| overlap) {
                    let produced = self
                        .stream
                        .record_event(None)
                        .map_err(|e| format!("record PP producer: {e}"))?;
                    stream_wait_event_cross_ctx(copy, &produced)
                        .map_err(|e| format!("wait PP producer: {e}"))?;
                    copy
                } else {
                    &self.stream
                };
                if let Some(trace) = &mut self.trace {
                    trace.mark(transfer, step_id, m, "copy_start")?;
                }
                unsafe {
                    memcpy_peer_async(
                        peer.hidden_slot_ptrs[slot],
                        &peer.ctx,
                        self.scratch.hidden_slots[slot].cu_deviceptr(),
                        &self.ctx,
                        num_bytes,
                        transfer,
                    )
                    .map_err(|e| format!("stage P2P copy: {e}"))?;
                }
                if let Some(trace) = &mut self.trace {
                    trace.mark(transfer, step_id, m, "copy_end")?;
                }
                transfer
                    .record_event(None)
                    .map_err(|e| format!("record P2P event: {e}"))?
            };

            peer.handoff_tx.send(StageHandoff {
                meta: metadata(),
                ready_event,
                tiles: Vec::new(),
            })?;
        } else {
            let n_sample = self.host_meta[slot].sample_indices.len();
            if self.ring {
                let output = self.copy_stream.as_ref().unwrap();
                let produced = self.stream.record_event(None).map_err(|e| e.to_string())?;
                stream_wait_event_cross_ctx(output, &produced).map_err(|e| e.to_string())?;
                if let Some(t) = &mut self.trace {
                    t.mark(output, step_id, m, "output_start")?;
                }
                self.drain.as_ref().unwrap().queue(
                    output,
                    &self.scratch,
                    slot,
                    step_id,
                    n_sample,
                )?;
                if let Some(t) = &mut self.trace {
                    t.mark(output, step_id, m, "output_end")?;
                }
                return Ok(());
            }
            if n_sample > 0 {
                let argmax_vals = self
                    .scratch
                    .argmax_vals
                    .as_ref()
                    .ok_or("missing argmax_vals on last stage")?;
                let argmax_ids = self
                    .scratch
                    .argmax_ids
                    .as_ref()
                    .ok_or("missing argmax_ids on last stage")?;
                let mut vals = vec![0.0f32; n_sample];
                let mut ids = vec![0u32; n_sample];
                unsafe {
                    memcpy_dtoh_prefix(&mut vals, argmax_vals.cu_deviceptr(), &self.stream)
                        .map_err(|e| format!("dtoh argmax_vals: {e}"))?;
                    memcpy_dtoh_prefix(&mut ids, argmax_ids.cu_deviceptr(), &self.stream)
                        .map_err(|e| format!("dtoh argmax_ids: {e}"))?;
                }

                self.coord_tx
                    .send(WorkerOutput::Sampled {
                        slot,
                        step_id,
                        tp_rank: self.placement.tp_rank,
                        vals,
                        ids,
                    })
                    .map_err(|_| "coord channel closed".to_string())?;
            } else {
                self.stream
                    .synchronize()
                    .map_err(|e| format!("sync intermediate chunk: {e}"))?;
                self.coord_tx
                    .send(WorkerOutput::ChunkDone {
                        slot,
                        step_id,
                        tp_rank: self.placement.tp_rank,
                    })
                    .map_err(|_| "coord channel closed".to_string())?;
            }
        }

        Ok(())
    }
}
