//! Per-GPU synchronous inference worker.
//!
//! Each GPU owns a dedicated OS thread holding its `CudaContext`, `CudaStream`,
//! `CublasHandle`, `NcclComm` (for its TP group), `StageWeights`, `StageKvCache`,
//! `ScratchBuffers`, and P2P peer destination pointers for the next PP stage.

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
use crate::kernels::cuda_ffi::ChugCudaLib;
use crate::kernels::fused;
use crate::model::config::ModelConfig;
use crate::model::weights::StageWeights;
use crate::runtime::cublas::{AutotunedAlgos, CublasHandle};
use crate::runtime::kv_cache::{ScratchBuffers, StageKvCache};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Boundary {
    Dma,
    Push,
    Local,
    Stream,
}

/// A single microbatch work unit flowing through the pipeline.
#[derive(Clone, Debug)]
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
}

/// Message passed from stage `s` to stage `s+1` for the same `tp_rank`.
pub struct StageHandoff {
    pub meta: MicrobatchMeta,
    /// GPU event recorded on stage `s`'s stream right after `cuMemcpyPeerAsync` into
    /// stage `s+1`'s `hidden_slots[meta.slot]`.
    pub ready_event: CudaEvent,
}

/// Message from a worker to the coordinator (or previous stage).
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
    /// Stage 0 receives microbatches directly from the coordinator.
    RunMicrobatch(MicrobatchMeta),
    /// Shutdown cleanly.
    Shutdown,
}

/// Peer destination info for handing off hidden states to stage `pp_rank + 1`.
#[derive(Clone)]
pub struct NextStagePeer {
    pub sibling: Option<(Vec<u64>, Vec<u64>)>,
    pub ctx: Arc<CudaContext>,
    pub hidden_slot_ptrs: Vec<u64>,
    pub handoff_tx: Sender<StageHandoff>,
}

/// Direct NVLink/P2P peer pointers for fused 2-GPU TP all-reduce + residual + RMSNorm.
#[derive(Clone, Copy, Debug)]
pub struct Tp2Peer {
    pub proj_out_ptrs: [u64; 2],
    pub embed_ptr: u64,
    pub flag_ptr: u64,
}

/// Hierarchical 2-level NVLink->PCIe P2P peer pointers for 4-GPU TP all-reduce + residual + RMSNorm.
#[derive(Clone, Copy, Debug)]
pub struct Tp4Peer {
    pub nvlink_proj_out_ptrs: [u64; 2],
    pub nvlink_embed_ptr: u64,
    pub nvlink_flag_ptr: u64,
    pub pcie_pair_sum_ptrs: [u64; 2],
    pub pcie_flag_ptr: u64,
}

/// Held alive per slot so async H2D copies never read freed host memory.
#[derive(Default)]
struct SlotHostMeta {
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
    ring: bool,
    reduction_stream: Arc<CudaStream>,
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
    pub tp4_peer: Option<Tp4Peer>,
    pub next_peer: Option<NextStagePeer>,
    pub coord_tx: Sender<WorkerOutput>,
    host_meta: Vec<SlotHostMeta>,
    graph_limit: usize,
    recent_shapes: std::collections::VecDeque<(usize, bool, Boundary)>,
    warmed_decode_keys: HashSet<(usize, usize, bool, Boundary)>,
    decode_graphs: HashMap<(usize, usize, bool, Boundary), CudaGraphExec>,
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
            host_meta.push(SlotHostMeta::default());
        }

        Ok(Self {
            fence,
            reduction_stream: ctx.new_stream().map_err(|e| format!("TP stream: {e}"))?,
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
            tp4_peer,
            next_peer,
            coord_tx,
            host_meta,
            graph_limit: std::env::var("CHUG_GRAPH_SHAPES")
                .map_or(Ok(0), |s| s.parse::<usize>())
                .map_err(|_| "CHUG_GRAPH_SHAPES must be a nonnegative integer")?,
            recent_shapes: Default::default(),
            warmed_decode_keys: HashSet::new(),
            decode_graphs: HashMap::new(),
        })
    }

    pub fn run_loop(
        mut self,
        cmd_rx: Option<Receiver<WorkerCommand>>,
        handoff_rx: Option<Receiver<StageHandoff>>,
    ) {
        if let Err(e) = self.ctx.bind_to_thread() {
            let _ = self
                .coord_tx
                .send(WorkerOutput::Error(format!("bind_to_thread: {e}")));
            return;
        }

        if self.placement.is_first_stage {
            let rx = cmd_rx.expect("stage 0 must have cmd_rx");
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    WorkerCommand::RunMicrobatch(meta) => {
                        if let Err(e) = self.execute_stage(meta, None) {
                            let _ = self.coord_tx.send(WorkerOutput::Error(e));
                            break;
                        }
                    }
                    WorkerCommand::Shutdown => break,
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

    fn execute_stage(
        &mut self,
        meta: MicrobatchMeta,
        incoming_event: Option<CudaEvent>,
    ) -> Result<(), String> {
        let slot = meta.slot;
        self.ring = meta.ring;
        self.boundary = if self.next_peer.is_some() {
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

            // Stage 0: copy token_ids H2D before compute/graph launch.
            if self.placement.is_first_stage {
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
                || (self.tp4_peer.is_some() && m <= 16))
            && std::env::var("CHUG_PROFILE").as_deref() != Ok("1");
        let graph_key = (slot, m, self.ring, self.boundary);

        if can_graph {
            // Keep slots of a given decode shape together: dropping individual
            // slot graphs can induce a miss on every step of a round robin.
            if self.graph_limit > 0 {
                let shape = (m, self.ring, self.boundary);
                if self.recent_shapes.back() != Some(&shape) {
                    self.recent_shapes.retain(|s| s != &shape);
                    if self.recent_shapes.len() == self.graph_limit {
                        let old = self.recent_shapes.pop_front().unwrap();
                        let keep = |&(_, rows, ring, boundary): &(usize, usize, bool, Boundary)| {
                            (rows, ring, boundary) != old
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
                );
            }
        }

        let capturing = can_graph && self.warmed_decode_keys.contains(&graph_key);
        if capturing {
            stream_begin_capture(&self.stream).map_err(|e| format!("stream_begin_capture: {e}"))?;
        }

        self.enqueue_stage_compute(slot, m, meta.sample_all_sequential, meta.step_id)?;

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
            if let Some(peer) = self.tp2_peer {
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

    fn enqueue_stage_compute(
        &mut self,
        slot: usize,
        m: usize,
        sample_all_sequential: bool,
        step_id: usize,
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
        let num_local = self.weights.layers.len();

        let launch_p2p_barrier = self
            .fused_mod
            .prepare_p2p_barrier_2gpu(LaunchConfig1D::new(1, 1, 0))
            .map_err(|e| format!("prepare p2p_barrier_2gpu: {e}"))?;

        // Stage 0: vocab-parallel embedding lookup + TP all-reduce + initial input_layernorm.
        if self.placement.is_first_stage {
            let embed = self
                .weights
                .embed_tokens
                .as_ref()
                .ok_or("missing embed_tokens on stage 0")?;
            let launch_emb = self
                .fused_mod
                .prepare_embed_lookup::<Bf16>(LaunchConfig1D::new(m as u32, 256, 0))
                .map_err(|e| format!("prepare embed_lookup: {e}"))?;

            if let Some(peer) = self.tp4_peer.filter(|_| m <= 16) {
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
                        &self.weights.layers[0].input_layernorm,
                        &mut self.scratch.norm_buf,
                        m as u32,
                        h as u32,
                        eps,
                    )
                    .map_err(|e| format!("launch p2p_embed_sum_rmsnorm(tp4): {e}"))?;
            } else if let Some(peer) = self.tp2_peer {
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
                        &self.weights.layers[0].input_layernorm,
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
                            &self.weights.layers[0].input_layernorm,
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
                    &self.weights.layers[0].input_layernorm,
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

        // Group prefill tokens into contiguous per-sequence spans for FlashAttention-2.
        let use_flash_prefill = !sample_all_sequential && hd == 128 && m >= 32;
        let mut prefill_spans: Vec<(usize, u32, u32, usize)> = Vec::new();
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
                prefill_spans.push((idx, sid, p0, len));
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
        let tiled = tile > 0
            && (!schedule.decode_only || sample_all_sequential)
            && m > tile
            && !do_profile
            && ((self.tp2_peer.is_some() && !sample_all_sequential && h % 8 == 0)
                || (self.placement.tp_size == 4 && self.nccl.is_some() && m > 16));

        for l in 0..num_local {
            // The last TP2 residual has no following layer norm.
            let tiled_down = tiled && (self.tp2_peer.is_none() || l + 1 < num_local);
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
                    self.kv.max_seq_len as u32,
                    u32::from(self.weights.layers[l].has_qk_norm),
                    eps,
                    theta,
                )
                .map_err(|e| format!("layer {l} qk_norm_rope_kv_scatter: {e}"))?;
            if do_profile {
                let _ = self.stream.synchronize();
                t_qk += ts.elapsed().as_secs_f64() * 1000.0;
            }

            // 3. Batched GQA attention (FlashAttention-2 mma.sync for prefill; GQA shared-KV / Split-KV for decode)
            let ts = sync_t(&self.stream, do_profile);
            if use_flash_prefill {
                for &(tok_off, seq_id, q_pos0, span_len) in &prefill_spans {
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
                                self.kv.max_seq_len,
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
                            self.kv.max_seq_len,
                            attn_scale,
                        )
                        .map_err(|e| format!("layer {l} flash_decode_gqa: {e}"))?;
                }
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
                        self.kv.max_seq_len as u32,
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
                        self.kv.max_seq_len as u32,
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
            if tiled {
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
            if tiled && self.tp2_peer.is_some() {
                // project_tiles already updated hidden and norm_buf.
            } else if let Some(peer) = self.tp4_peer.filter(|_| m <= 16) {
                let ps_bufs = self
                    .scratch
                    .pair_sum_bufs
                    .as_ref()
                    .ok_or("missing pair_sum_bufs for tp4")?;
                let local_nv_flag = self.scratch.ar_flag.cu_deviceptr();
                let local_pcie_flag = local_nv_flag + 8;
                let ts = sync_t(&self.stream, do_profile);
                unsafe {
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_nv_flag, peer.nvlink_flag_ptr)
                        .map_err(|e| format!("layer {l} tp4 nvlink barrier(attn): {e}"))?;
                    self.cuda_lib
                        .p2p_pair_sum_vec8(
                            &self.stream,
                            self.scratch.proj_out_bufs[0].cu_deviceptr(),
                            peer.nvlink_proj_out_ptrs[0],
                            ps_bufs[0].cu_deviceptr(),
                            m * h,
                        )
                        .map_err(|e| format!("layer {l} tp4 nvlink pair_sum(attn): {e}"))?;
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_pcie_flag, peer.pcie_flag_ptr)
                        .map_err(|e| format!("layer {l} tp4 pcie barrier(attn): {e}"))?;
                }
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
                            peer.pcie_pair_sum_ptrs[0],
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
            } else if let Some(peer) = self.tp2_peer {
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
                                self.scratch.proj_out_bufs[0].cu_deviceptr(),
                                peer.proj_out_ptrs[0],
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
                if let Some(nccl) = self.nccl.as_mut().filter(|_| !tiled) {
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
            let boundary = l + 1 == num_local && self.boundary != Boundary::Dma;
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
                if let Some(peer) = self.tp2_peer {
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
            if custom {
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
            if emit || (boundary && self.boundary == Boundary::Push) {
                // Last-arriving CTAs may have written either rank's output.
                // Neither receiver can consume its slot until both ranks finish.
                if let Some(peer) = self.tp2_peer {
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
            } else if let Some(peer) = self.tp4_peer.filter(|_| m <= 16) {
                let ps_bufs = self
                    .scratch
                    .pair_sum_bufs
                    .as_ref()
                    .ok_or("missing pair_sum_bufs for tp4")?;
                let local_nv_flag = self.scratch.ar_flag.cu_deviceptr();
                let local_pcie_flag = local_nv_flag + 8;
                let ts = sync_t(&self.stream, do_profile);
                unsafe {
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_nv_flag, peer.nvlink_flag_ptr)
                        .map_err(|e| format!("layer {l} tp4 nvlink barrier(mlp): {e}"))?;
                    self.cuda_lib
                        .p2p_pair_sum_vec8(
                            &self.stream,
                            self.scratch.proj_out_bufs[1].cu_deviceptr(),
                            peer.nvlink_proj_out_ptrs[1],
                            ps_bufs[1].cu_deviceptr(),
                            m * h,
                        )
                        .map_err(|e| format!("layer {l} tp4 nvlink pair_sum(mlp): {e}"))?;
                    self.cuda_lib
                        .p2p_barrier_2gpu(&self.stream, local_pcie_flag, peer.pcie_flag_ptr)
                        .map_err(|e| format!("layer {l} tp4 pcie barrier(mlp): {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_ar += ts.elapsed().as_secs_f64() * 1000.0;
                }
                let ts = sync_t(&self.stream, do_profile);
                if l + 1 < num_local {
                    unsafe {
                        self.cuda_lib
                            .p2p_add2_rmsnorm_vec8(
                                &self.stream,
                                self.scratch.hidden_slots[slot].cu_deviceptr(),
                                ps_bufs[1].cu_deviceptr(),
                                peer.pcie_pair_sum_ptrs[1],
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
                            peer.pcie_pair_sum_ptrs[1],
                            n_elems,
                        )
                        .map_err(|e| format!("layer {l} tp4 p2p_add2_inplace_n: {e}"))?;
                }
                if do_profile {
                    let _ = self.stream.synchronize();
                    t_rms += ts.elapsed().as_secs_f64() * 1000.0;
                }
            } else if let Some(peer) = self.tp2_peer {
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
                if l + 1 < num_local {
                    if (h & 7) == 0 {
                        unsafe {
                            self.cuda_lib
                                .p2p_add2_rmsnorm_vec8(
                                    &self.stream,
                                    self.scratch.hidden_slots[slot].cu_deviceptr(),
                                    self.scratch.proj_out_bufs[1].cu_deviceptr(),
                                    peer.proj_out_ptrs[1],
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
                } else {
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
                            peer.proj_out_ptrs[1],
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
                if let Some(nccl) = self.nccl.as_mut().filter(|_| !tiled_down) {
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
                if l + 1 < num_local {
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

        // Final norm + lm_head + argmax (if last stage; P2P copy for non-last stage happens in finish_stage_after_compute).
        if self.next_peer.is_none() {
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

                let vocab_shard = self.weights.vocab_end - self.weights.vocab_start;
                if (1..=4).contains(&n_sample) && (h & 255) == 0 {
                    unsafe {
                        self.cuda_lib
                            .bf16_gemv_small_m(
                                &self.stream,
                                self.scratch.norm_buf.cu_deviceptr(),
                                lm_head.cu_deviceptr(),
                                logits_buf.cu_deviceptr(),
                                n_sample,
                                vocab_shard,
                                h,
                            )
                            .map_err(|e| format!("lm_head gemv: {e}"))?;
                    }
                } else {
                    let lm_m = if sample_all_sequential && n_sample == m {
                        m_gemm.min(self.scratch.max_sample_seqs)
                    } else {
                        n_sample
                    };
                    unsafe {
                        self.cublas
                            .linear_raw::<Bf16>(
                                &self.stream,
                                self.scratch.norm_buf.cu_deviceptr(),
                                lm_head.cu_deviceptr(),
                                logits_buf.cu_deviceptr(),
                                lm_m,
                                vocab_shard,
                                h,
                                1.0,
                                0.0,
                            )
                            .map_err(|e| format!("lm_head gemm: {e}"))?;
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
    ) -> Result<(), String> {
        if let Some(trace) = &mut self.trace {
            trace.mark(&self.stream, step_id, m, "compute_end")?;
        }
        if let Some(peer) = self.next_peer.as_ref() {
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

            let handoff_meta = MicrobatchMeta {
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
            };
            peer.handoff_tx
                .send(StageHandoff {
                    meta: handoff_meta,
                    ready_event,
                })
                .map_err(|_| "next stage handoff channel closed".to_string())?;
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
