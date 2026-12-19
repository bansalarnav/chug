//! Multi-GPU TP+PP pipelined inference coordinator.
//!
//! Spawns 1 dedicated OS thread per GPU and drives microbatch
//! pipelining across PP stages with slot-buffered P2P hidden-state transfers
//! and vocab-parallel argmax sampling.

mod arena;
pub mod live;
pub mod net;
pub mod tune;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use cuda_core::CudaContext;

use crate::distributed::nccl::NcclComm;
use crate::distributed::p2p::enable_all_peer_access;
use crate::distributed::topology::ParallelConfig;
use crate::engine::worker::{
    Boundary, GpuWorker, KernelPlan, HandoffSender, MicrobatchMeta, NextStagePeer, PeerFence, ProjectionTiles,
    StageHandoff, Tp2Peer, Tp4Peer, WorkerCommand, WorkerOutput,
};
use crate::model::config::ModelConfig;
use crate::model::safetensors::SafetensorsStore;
use crate::model::weights::StageWeights;
use crate::runtime::cublas::{AutotunedAlgos, CublasHandle};
use crate::runtime::kv_cache::{ScratchBuffers, StageKvCache};

#[derive(Clone, Debug)]
pub struct BatchGenerationResult {
    pub output_tokens: Vec<Vec<u32>>,
    pub ttft_ms: Vec<f64>,
    pub tpot_ms: Vec<f64>,
    pub e2e_ms: Vec<f64>,
    pub total_elapsed_s: f64,
    pub total_output_tokens: usize,
    pub aggregate_output_tok_s: f64,
}

// Only immutable data is shared between concurrent pipelines. In particular,
// TP peer pointers, graph executables and KV addresses belong to one lane.
struct SharedModel {
    concurrent: Arc<std::sync::atomic::AtomicBool>,
    weights: Vec<Arc<StageWeights>>,
    trace_origins: Vec<Arc<cuda_core::CudaEvent>>,
    contexts: Vec<Arc<CudaContext>>,
    autotuned: AutotunedAlgos,
    p2p_pairs: usize,
}

/// A lane can only be driven alongside its parent, with matching TP fences.
pub struct IndependentLane(PipelineEngine);

pub struct PipelineEngine {
    model: Arc<SharedModel>,
    tiles: Arc<std::sync::RwLock<ProjectionTiles>>,
    pub cfg: ModelConfig,
    pub parallel: ParallelConfig,
    pub max_seqs: usize,
    pub max_seq_len: usize,
    /// Optional process-local budget in KV positions, per layer.
    kv_tokens: Option<usize>,
    pub max_batch_tokens: usize,
    num_slots: usize,
    active_slots: usize,
    balance_prefill: bool,
    overlap: bool,
    boundary: Boundary,
    plan: KernelPlan,
    cut_plans: std::collections::HashMap<(usize, bool), Boundary>,
    ring: bool,
    ring_allocated: bool,
    merge_pairs: bool,
    head_helper: bool,
    sharded_head: bool,
    peer_only: bool,
    busy_prefill_cap: Option<usize>,
    live_target_ms: Option<usize>,
    mix_live: bool,
    stage0_txs: Vec<Sender<WorkerCommand>>,
    coord_rx: Receiver<WorkerOutput>,
    handles: Vec<JoinHandle<()>>,
    next_step_id: usize,
}

impl PipelineEngine {
    pub fn load(
        model_dir: &Path,
        parallel: ParallelConfig,
        max_seqs: usize,
        max_seq_len: usize,
        max_batch_tokens: usize,
    ) -> Result<Self, String> {
        let cfg = ModelConfig::from_dir(model_dir)?;
        cfg.validate_tp(parallel.tp_size)?;
        let store = Arc::new(SafetensorsStore::open(model_dir)?);
        Self::start(
            cfg,
            parallel,
            max_seqs,
            max_seq_len,
            max_batch_tokens,
            Some(store),
            None,
            None,
        )
    }

    /// A separately scheduled batch on the same GPUs. Each lane owns a
    /// disjoint KV arena so even identical local sequence IDs cannot alias.
    pub fn fork_lane(
        &self,
        max_seqs: usize,
        max_seq_len: usize,
    ) -> Result<IndependentLane, String> {
        if self.parallel.tp_size > 2 || max_seqs == 0 || max_seq_len == 0 {
            return Err("independent lanes require TP1 or TP2 and nonempty capacity".into());
        }
        Self::start(
            self.cfg.clone(),
            self.parallel.clone(),
            max_seqs,
            max_seq_len,
            self.max_batch_tokens,
            None,
            Some(self.model.clone()),
            None,
        )
        .map(IndependentLane)
    }

    /// Run disjoint batches on the same weights. Host-exchanged events on
    /// both lanes prevent circular waits between independent device barriers.
    pub fn generate_concurrent(
        &mut self,
        lane: &mut IndependentLane,
        left: &[Vec<u32>],
        right: &[Vec<u32>],
        output: usize,
    ) -> Result<(BatchGenerationResult, BatchGenerationResult), String> {
        if !Arc::ptr_eq(&self.model, &lane.0.model) {
            return Err("lane belongs to another pipeline".into());
        }
        lane.0
            .set_pipeline_schedule(self.active_slots, self.overlap)?;
        lane.0.set_balance_prefill(self.balance_prefill);
        self.model
            .concurrent
            .store(true, std::sync::atomic::Ordering::Release);
        let result = thread::scope(|scope| {
            let worker = scope.spawn(|| lane.0.generate_batch(right, output, false));
            let a = self.generate_batch(left, output, false);
            let b = worker.join().map_err(|_| "second lane panicked")?;
            Ok((a?, b?))
        });
        self.model
            .concurrent
            .store(false, std::sync::atomic::Ordering::Release);
        result
    }

    /// Zero disables tiling. A schedule change is safe between completed bursts.
    pub fn set_projection_tiles(&mut self, schedule: ProjectionTiles) -> Result<(), String> {
        let rows = schedule.rows;
        if rows != 0 && self.plan.requires_unsliced() {
            return Err("TP4 kernel plans require unsliced projections".into());
        }
        if rows != 0 && (rows < 16 || rows % 8 != 0 || rows > self.max_batch_tokens) {
            return Err("tile rows must be 0 or a multiple of 8 in 16..=max_batch_tokens".into());
        }
        *self.tiles.write().map_err(|_| "tile schedule poisoned")? = schedule;
        Ok(())
    }

    fn start(
        cfg: ModelConfig,
        parallel: ParallelConfig,
        max_seqs: usize,
        max_seq_len: usize,
        max_batch_tokens: usize,
        store: Option<Arc<SafetensorsStore>>,
        shared: Option<Arc<SharedModel>>,
        node: Option<net::Node>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let kv_tokens = std::env::var("CHUG_KV_TOKENS").ok()
            .map(|s|s.parse::<usize>().ok()
                .filter(|&n| n>=max_seq_len && n<=i32::MAX as usize)
                .ok_or("CHUG_KV_TOKENS must fit one maximum length sequence and an i32 index"))
            .transpose()?;
        if kv_tokens.is_some() && node.is_some() {
            return Err("contiguous KV reservations require a local pipeline".into());
        }
        if max_seq_len == 0 || max_seq_len > i32::MAX as usize || max_seqs==0 || max_seqs > i32::MAX as usize || max_batch_tokens == 0 {
            return Err("invalid KV dimensions or token budget".into());
        }
        let tiles = Arc::new(std::sync::RwLock::new(ProjectionTiles::default()));
        let v_stages = match std::env::var("CHUG_PP_V") {
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or("CHUG_PP_V must be a positive integer")?,
            Err(_) => 1,
        };
        if v_stages > 1 && parallel.pp_size < 2 {
            return Err("CHUG_PP_V > 1 requires pp_size >= 2".into());
        }
        let default_slots = parallel.pp_size * v_stages;
        let num_slots = match std::env::var("CHUG_PP_SLOTS") {
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or("CHUG_PP_SLOTS must be a positive integer")?,
            Err(_) => default_slots,
        };
        if num_slots < parallel.pp_size || num_slots > max_seqs.max(default_slots) {
            return Err("CHUG_PP_SLOTS must be between pp_size and max(max_seqs, pp_size*v_stages)".into());
        }
        let mut placements = parallel.placements_interleaved(cfg.num_hidden_layers, v_stages);
        // The last stage also owns the vocabulary projection. Shift whole
        // layers at load time, keeping the network and cache order intact.
        if let Ok(value) = std::env::var("CHUG_PP_LAYERS") {
            if v_stages > 1 {
                return Err("CHUG_PP_LAYERS cannot be combined with CHUG_PP_V > 1".into());
            }
            let counts = if value == "auto" {
                // Hidden size, dtype size and 1 / TP factor out of the
                // comparison. Q and KV can have different widths.
                let layer = 2 * (cfg.num_attention_heads + cfg.num_key_value_heads)
                    * cfg.head_dim + 3 * cfg.intermediate_size;
                distribute_layers(parallel.pp_size, cfg.num_hidden_layers, layer, cfg.vocab_size)
            } else {
                value.split(',')
                    .map(|v| v.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "expected auto or layer counts separated by commas")?
            };
            if counts.len() != parallel.pp_size
                || counts.contains(&0)
                || counts.iter().copied().try_fold(0usize, usize::checked_add)
                    != Some(cfg.num_hidden_layers)
            {
                return Err(
                    "CHUG_PP_LAYERS needs one positive count per stage summing to the model depth"
                        .into(),
                );
            }
            let mut offset = 0;
            for (ranks, n) in placements.chunks_mut(parallel.tp_size).zip(counts) {
                for p in ranks {
                    p.layer_start = offset;
                    p.layer_end = offset + n;
                    p.layer_ranges = vec![(offset, offset + n)];
                    p.vstage_local_ranges = vec![(0, n)];
                }
                offset += n;
            }
        }
        if let Some(model) = &shared {
            if placements
                .iter()
                .zip(&model.weights)
                .any(|(p, w)| p.total_local_layers() != w.layers.len())
            {
                return Err("shared lane must keep the same layer partition".into());
            }
        }

        if let Some(node) = &node {
            placements.retain(|p| p.pp_rank == node.stage);
            if std::env::var("CHUG_PP_RING").as_deref() == Ok("1")
                || std::env::var("CHUG_BOUNDARY").is_ok()
            {
                return Err("TCP mode uses standard I/O and DMA".into());
            }
        }
        let local_stages = placements.len() / parallel.tp_size;
        // 1. Create CUDA contexts and non-blocking streams for all participating GPUs.
        let mut contexts = Vec::with_capacity(placements.len());
        let mut streams = Vec::with_capacity(placements.len());
        for (idx, p) in placements.iter().enumerate() {
            let ctx = match &shared {
                Some(model) => Arc::clone(&model.contexts[idx]),
                None => CudaContext::new(p.device_id as usize)
                    .map_err(|e| format!("CudaContext::new({}) failed: {e}", p.device_id))?,
            };
            let stream = ctx
                .new_stream()
                .map_err(|e| format!("CudaContext::new_stream({}) failed: {e}", p.device_id))?;
            contexts.push(ctx);
            streams.push(stream);
        }

        // 2. Enable P2P access across all capable GPU pairs (NVLink + PCIe).
        let p2p_pairs = match &shared {
            Some(model) => model.p2p_pairs,
            None => enable_all_peer_access(&contexts)
                .map_err(|e| format!("enable_all_peer_access failed: {e}"))?,
        };

        // 3. Initialize one NCCL communicator per PP stage (skip for TP2 P2P or TP4 DMA, saving ~300 MiB/GPU).
        let tp4_dma = std::env::var("CHUG_TP4_DMA").as_deref() == Ok("1");
        // A peer-only TP4 engine cannot fall back to a collective that
        // was never initialized. Check the layout now and each later plan
        // change, including benchmark controls and extra execution lanes.
        let peer_only = std::env::var("CHUG_TP4_PEER_ONLY").as_deref()==Ok("1");
        if peer_only && (node.is_some() || tp4_dma || parallel.tp_size!=4
            || p2p_pairs!=placements.len()*(placements.len()-1))
        {
            return Err("CHUG_TP4_PEER_ONLY requires local TP4, full peer access and unsliced projections".into());
        }
        let need_nccl = parallel.tp_size > 1 && !peer_only
            && !(parallel.tp_size == 2 && p2p_pairs > 0)
            && !(parallel.tp_size == 4 && p2p_pairs >= 12 && tp4_dma);
        let mut stage_nccls: Vec<Vec<Option<NcclComm>>> = Vec::with_capacity(parallel.pp_size);
        for pp_rank in 0..local_stages {
            if need_nccl {
                let devs = parallel.stage_devices(pp_rank);
                let comms = NcclComm::init_all(devs)
                    .map_err(|e| format!("NcclComm::init_all(stage {pp_rank}, {devs:?}): {e}"))?;
                stage_nccls.push(comms.into_iter().map(Some).collect());
            } else {
                stage_nccls.push((0..parallel.tp_size).map(|_| None).collect());
            }
        }

        let busy_prefill_cap = std::env::var("CHUG_LIVE_BUSY_PREFILL_CHUNK")
            .ok()
            .map(|s| {
                s.parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or("CHUG_LIVE_BUSY_PREFILL_CHUNK must be a positive integer")
            })
            .transpose()?;
        let live_target_ms = std::env::var("CHUG_LIVE_TARGET_MS")
            .ok()
            .map(|s| s.parse::<usize>().ok().filter(|&n| n > 0)
                .ok_or("CHUG_LIVE_TARGET_MS must be a positive integer"))
            .transpose()?;
        let (head_helper,sharded_head) = match std::env::var("CHUG_PP_SPLIT_HEAD").as_deref() {
            Err(_) | Ok("0") => (false,false),
            Ok("1" | "compare") => (true,false),
            Ok("shard") => (true,true),
            _ => return Err("CHUG_PP_SPLIT_HEAD expects 0, 1, compare or shard".into()),
        };
        if let Some(model) = &shared
            && sharded_head != model.weights.iter().any(|w| w.helper_lm.is_some())
        {
            return Err("cannot change LM sharding on shared weights".into());
        }
        if head_helper && (node.is_some() || parallel.tp_size != 1 || parallel.pp_size < 2
            || p2p_pairs != placements.len() * (placements.len() - 1)
            || cfg.vocab_size < 2)
        {
            return Err("split-head requires local PP with peer access and TP=1".into());
        }
        // Share a single host table across ranks. Compare mode keeps both
        // copies so timing and parity checks can reuse the same GEMM plans.
        let (use_host, device_embed) = match std::env::var("CHUG_HOST_EMBED").as_deref() {
            Ok("1") => (true, false),
            Ok("compare") => (true, true),
            Err(_) | Ok("0") => (false, true),
            _ => return Err("CHUG_HOST_EMBED expects 0, 1 or compare".into()),
        };
        let host_embed = if use_host && shared.is_none()
            && placements.iter().any(|p| p.is_first_stage)
        {
            let table = store.as_ref().ok_or("missing model store")?
                .read_bf16("model.embed_tokens.weight")?;
            if table.len() != cfg.hidden_size * cfg.vocab_size {
                return Err("embedding table does not match vocabulary and hidden size".into());
            }
            eprintln!("[chug] shared CPU embeddings {:.2} GiB, keep GPU copy={device_embed}",
                      (2 * table.len()) as f64 / 1073741824.);
            Some(Arc::new(table))
        } else {
            None
        };

        // 4. Load sharded weights, KV caches, and scratch buffers in parallel across GPUs.
        let max_sample_seqs = max_seqs.next_multiple_of(16).max(16);
        let loaded: Vec<Result<(Arc<StageWeights>, StageKvCache, ScratchBuffers), String>> =
            thread::scope(|s| {
                let mut tasks = Vec::with_capacity(placements.len());
                for (idx, placement) in placements.iter().enumerate() {
                    let store = store.clone();
                    let embedding = host_embed.clone().filter(|_| placement.is_first_stage);
                    let resident = shared.as_ref().map(|model| model.weights[idx].clone());
                    let cfg = cfg.clone();
                    let placement = placement.clone();
                    let ctx = Arc::clone(&contexts[idx]);
                    let stream = Arc::clone(&streams[idx]);
                    tasks.push(s.spawn(move || {
                        ctx.bind_to_thread()
                            .map_err(|e| format!("gpu {} bind: {e}", placement.device_id))?;
                        let weights = match resident {
                            Some(weights) => weights,
                            None => Arc::new(StageWeights::load_with_embedding(
                                store.as_deref().ok_or("missing model store")?,
                                &cfg,
                                &placement,
                                &stream,
                                embedding,
                                device_embed,
                                sharded_head,
                            )?),
                        };
                        let kv =
                            StageKvCache::with_budget(&cfg, &placement, max_seqs, max_seq_len, kv_tokens,&stream)?;
                        let scratch = ScratchBuffers::new(
                            &cfg,
                            &placement,
                            max_batch_tokens,
                            max_sample_seqs,
                            num_slots,
                            &stream,
                        )?;
                        stream.synchronize().map_err(|e| {
                            format!("gpu {} sync after load: {e}", placement.device_id)
                        })?;
                        Ok((weights, kv, scratch))
                    }));
                }
                tasks
                    .into_iter()
                    .map(|h| h.join().map_err(|_| "loader thread panicked".to_string())?)
                    .collect()
            });

        let mut weights_vec = Vec::with_capacity(placements.len());
        let mut kv_vec = Vec::with_capacity(placements.len());
        let mut scratch_vec = Vec::with_capacity(placements.len());
        let mut hidden_ptrs: Vec<Vec<u64>> = Vec::with_capacity(placements.len());
        let mut gate_ptrs = Vec::new();
        let mut proj_ptrs: Vec<[u64; 2]> = Vec::with_capacity(placements.len());
        let mut pair_sum_ptrs: Vec<[u64; 2]> = Vec::with_capacity(placements.len());
        let mut pcie_recv_ptrs: Vec<[u64; 2]> = Vec::with_capacity(placements.len());
        let mut embed_ptrs: Vec<u64> = Vec::with_capacity(placements.len());
        let mut flag_ptrs: Vec<u64> = Vec::with_capacity(placements.len());

        for (idx, res) in loaded.into_iter().enumerate() {
            let (w, kv, sc) = res?;
            if placements[idx].tp_rank == 0 {
                eprintln!(
                    "[chug] stage {} (gpu {}): weights={:.2} GiB, kv={:.2} GiB, scratch={:.2} GiB",
                    placements[idx].pp_rank,
                    placements[idx].device_id,
                    w.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    kv.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    sc.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            hidden_ptrs.push(sc.hidden_slots.iter().map(|b| b.cu_deviceptr()).collect());
            gate_ptrs.push(sc.gate_up_buf.cu_deviceptr());
            proj_ptrs.push([
                sc.proj_out_bufs[0].cu_deviceptr(),
                sc.proj_out_bufs[1].cu_deviceptr(),
            ]);
            pair_sum_ptrs.push(if let Some(ref ps) = sc.pair_sum_bufs {
                [ps[0].cu_deviceptr(), ps[1].cu_deviceptr()]
            } else {
                [0, 0]
            });
            pcie_recv_ptrs.push(if let Some(ref pr) = sc.pcie_recv_bufs {
                [pr[0].cu_deviceptr(), pr[1].cu_deviceptr()]
            } else {
                [0, 0]
            });
            embed_ptrs.push(sc.embed_buf.cu_deviceptr());
            flag_ptrs.push(sc.ar_flag.cu_deviceptr());
            weights_vec.push(w);
            kv_vec.push(kv);
            scratch_vec.push(sc);
        }

        // 4b. Startup single-GPU cuBLASLt top-16 autotuning for decode shapes (zero extra VRAM, race-free).
        let autotuned: AutotunedAlgos = if let Some(model) = &shared {
            model.autotuned.clone()
        } else if std::env::var("CHUG_AUTOTUNE").as_deref()==Ok("0") {
            AutotunedAlgos::new()
        } else {
            let t_at = Instant::now();
            let h = cfg.hidden_size;
            let n_q_local = cfg.num_attention_heads / parallel.tp_size;
            let n_kv_local = cfg.num_key_value_heads / parallel.tp_size;
            let inter_local = cfg.intermediate_size / parallel.tp_size;
            let hd = cfg.head_dim;
            let qkv_dim = (n_q_local + 2 * n_kv_local) * hd;
            let q_dim = n_q_local * hd;

            let tuner = CublasHandle::new(&contexts[0], AutotunedAlgos::new())
                .map_err(|e| format!("autotune cublas init: {e}"))?;
            let w0 = &weights_vec[0].layers[0];
            let sc0 = &scratch_vec[0];
            let mut jobs = Vec::new();
            let tp_overlap_slices: usize = std::env::var("CHUG_TP_OVERLAP_SLICES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            // Cover full and successively halved prompt chunks using
            // the allocated buffers. Keep the original decode search intact.
            let extended = std::env::var("CHUG_TUNE_PREFILL").as_deref()==Ok("1");
            for m in tune_rows(max_batch_tokens,extended) {
                if m <= max_batch_tokens {
                    jobs.push((
                        m,
                        qkv_dim,
                        h,
                        sc0.norm_buf.cu_deviceptr(),
                        w0.qkv_weight.cu_deviceptr(),
                        sc0.qkv_buf.cu_deviceptr(),
                    ));
                    jobs.push((
                        m,
                        h,
                        q_dim,
                        sc0.attn_out_buf.cu_deviceptr(),
                        w0.o_proj.cu_deviceptr(),
                        sc0.proj_out_bufs[0].cu_deviceptr(),
                    ));
                    if parallel.tp_size == 4
                        && tp_overlap_slices > 1
                        && h % tp_overlap_slices == 0
                    {
                        let h_s = h / tp_overlap_slices;
                        jobs.push((
                            m,
                            h_s,
                            q_dim,
                            sc0.attn_out_buf.cu_deviceptr(),
                            w0.o_proj.cu_deviceptr(),
                            sc0.proj_out_bufs[0].cu_deviceptr(),
                        ));
                        jobs.push((
                            m,
                            h_s,
                            inter_local,
                            sc0.swiglu_buf.cu_deviceptr(),
                            w0.down_proj.cu_deviceptr(),
                            sc0.proj_out_bufs[1].cu_deviceptr(),
                        ));
                    }
                    jobs.push((
                        m,
                        2 * inter_local,
                        h,
                        sc0.norm_buf.cu_deviceptr(),
                        w0.gate_up_weight.cu_deviceptr(),
                        sc0.gate_up_buf.cu_deviceptr(),
                    ));
                    jobs.push((
                        m,
                        h,
                        inter_local,
                        sc0.swiglu_buf.cu_deviceptr(),
                        w0.down_proj.cu_deviceptr(),
                        sc0.proj_out_bufs[1].cu_deviceptr(),
                    ));
                }
            }
            let mut algos = unsafe { tuner.autotune_bf16_shapes(&streams[0], &jobs) }
                .map_err(|e| format!("autotune layer shapes: {e}"))?;

            // Also autotune lm_head on the last stage's first GPU
            let last_idx = (local_stages - 1) * parallel.tp_size;
            if let (Some(lm_w), Some(lm_out)) = (
                weights_vec[last_idx].lm_head.as_ref(),
                scratch_vec[last_idx].logits_buf.as_ref(),
            ) {
                let vocab_shard = lm_w.len()/h;
                let tuner_lm = CublasHandle::new(&contexts[last_idx], AutotunedAlgos::new())
                    .map_err(|e| format!("autotune lm cublas init: {e}"))?;
                let mut lm_jobs = Vec::new();
                for m in [8usize, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 256, 512] {
                    if m <= max_sample_seqs && m <= max_batch_tokens {
                        lm_jobs.push((
                            m,
                            vocab_shard,
                            h,
                            scratch_vec[last_idx].norm_buf.cu_deviceptr(),
                            lm_w.cu_deviceptr(),
                            lm_out.cu_deviceptr(),
                        ));
                    }
                }
                let lm_algos =
                    unsafe { tuner_lm.autotune_bf16_shapes(&streams[last_idx], &lm_jobs) }
                        .map_err(|e| format!("autotune lm_head: {e}"))?;
                algos.extend(lm_algos);
            }
            eprintln!(
                "[chug] autotuned {} cuBLASLt BF16 plans in {:.2}s",
                algos.len(),
                t_at.elapsed().as_secs_f64()
            );
            algos
        };

        let concurrent = shared
            .as_ref()
            .map(|m| m.concurrent.clone())
            .unwrap_or_default();
        let mut fences: Vec<_> = if parallel.tp_size == 2 && !need_nccl {
            (0..local_stages)
                .flat_map(|_| PeerFence::pair(concurrent.clone()))
                .map(Some)
                .collect()
        } else {
            (0..placements.len()).map(|_| None).collect()
        };
        let model = if let Some(model) = shared {
            model
        } else {
            let mut trace_origins = Vec::new();
            if std::env::var("CHUG_LANE_TRACE").as_deref() == Ok("1") {
                for stream in &streams {
                    let origin = stream.record_event(Some(0)).map_err(|e| e.to_string())?;
                    origin.synchronize().map_err(|e| e.to_string())?;
                    trace_origins.push(Arc::new(origin));
                }
            }
            Arc::new(SharedModel {
                concurrent,
                trace_origins,
                weights: weights_vec.clone(),
                contexts: contexts.clone(),
                autotuned: autotuned.clone(),
                p2p_pairs,
            })
        };

        // 5. Wire up channels: coordinator <-> stage 0, stage s -> stage s+1, last stage -> coordinator.
        let (coord_tx, coord_rx) = mpsc::channel::<WorkerOutput>();
        let mut stage0_txs = Vec::with_capacity(parallel.tp_size);
        let mut cmd_rxs: Vec<Option<Receiver<WorkerCommand>>> =
            (0..placements.len()).map(|_| None).collect();
        let mut handoff_txs: Vec<Option<Sender<StageHandoff>>> =
            (0..placements.len()).map(|_| None).collect();
        let mut handoff_rxs: Vec<Option<Receiver<StageHandoff>>> =
            (0..placements.len()).map(|_| None).collect();

        for tp_rank in 0..parallel.tp_size {
            let (tx, rx) = mpsc::channel::<WorkerCommand>();
            stage0_txs.push(tx);
            cmd_rxs[tp_rank] = Some(rx);
        }

        for pp_rank in 0..local_stages.saturating_sub(1) {
            for tp_rank in 0..parallel.tp_size {
                let src_idx = pp_rank * parallel.tp_size + tp_rank;
                let dst_idx = (pp_rank + 1) * parallel.tp_size + tp_rank;
                let (tx, rx) = mpsc::channel::<StageHandoff>();
                handoff_txs[src_idx] = Some(tx);
                handoff_rxs[dst_idx] = Some(rx);
            }
        }

        // Flatten stage_nccls into global_rank order.
        let mut nccls_flat: Vec<Option<NcclComm>> = stage_nccls
            .into_iter()
            .flat_map(|v| v.into_iter())
            .collect();

        // Stage-0 TP lockstep ordering channels when v_stages > 1 and tp_size > 1.
        let mut stage0_order_txs: Vec<Option<Vec<Sender<bool>>>> =
            (0..placements.len()).map(|_| None).collect();
        let mut stage0_order_rxs: Vec<Option<Receiver<bool>>> =
            (0..placements.len()).map(|_| None).collect();
        if v_stages > 1 && parallel.tp_size > 1 && node.is_none() {
            let mut leader_txs = Vec::with_capacity(parallel.tp_size - 1);
            for tp_rank in 1..parallel.tp_size {
                let (tx, rx) = mpsc::channel::<bool>();
                leader_txs.push(tx);
                stage0_order_rxs[tp_rank] = Some(rx);
            }
            stage0_order_txs[0] = Some(leader_txs);
        }

        // 6. Spawn 1 OS thread per GPU worker.
        let mut handles = Vec::with_capacity(placements.len());
        let mut pcie_fences: Vec<Option<PeerFence>> = (0..placements.len()).map(|_| None).collect();
        if parallel.tp_size == 4 && p2p_pairs >= 12 {
            let active = Arc::new(std::sync::atomic::AtomicBool::new(true));
            for pp_rank in 0..local_stages {
                let base = pp_rank * 4;
                for pair in [base, base + 2] {
                    let [left, right] = PeerFence::pair(Arc::new(std::sync::atomic::AtomicBool::new(false)));
                    fences[pair] = Some(left);
                    fences[pair + 1] = Some(right);
                }
                let [f0, f2] = PeerFence::pair(active.clone());
                let [f1, f3] = PeerFence::pair(active.clone());
                pcie_fences[base] = Some(f0);
                pcie_fences[base + 1] = Some(f1);
                pcie_fences[base + 2] = Some(f2);
                pcie_fences[base + 3] = Some(f3);
            }
        }
        let mut workers_iter = weights_vec
            .into_iter()
            .zip(kv_vec)
            .zip(scratch_vec)
            .enumerate();

        while let Some((idx, ((weights, kv), scratch))) = workers_iter.next() {
            let placement = placements[idx].clone();
            let ctx = Arc::clone(&contexts[idx]);
            let stream = Arc::clone(&streams[idx]);
            let nccl = nccls_flat[idx].take();
            let next_peer = if !placement.is_last_stage && node.is_none() {
                let dst_idx = (placement.pp_rank + 1) * parallel.tp_size + placement.tp_rank;
                let other = dst_idx ^ 1;
                Some(NextStagePeer {
                    sibling: (parallel.tp_size == 2)
                        .then(|| (hidden_ptrs[idx ^ 1].clone(), hidden_ptrs[other].clone())),
                    ctx: Arc::clone(&contexts[dst_idx]),
                    hidden_slot_ptrs: hidden_ptrs[dst_idx].clone(),
                    handoff_tx: HandoffSender::Stage(handoff_txs[idx].take().unwrap()),
                })
            } else if placement.is_last_stage && v_stages > 1 && node.is_none() {
                // Interleaved virtual-stage PP: last physical stage loops back to stage 0.
                let dst_idx = placement.tp_rank;
                let other = dst_idx ^ 1;
                Some(NextStagePeer {
                    sibling: (parallel.tp_size == 2)
                        .then(|| (hidden_ptrs[idx ^ 1].clone(), hidden_ptrs[other].clone())),
                    ctx: Arc::clone(&contexts[dst_idx]),
                    hidden_slot_ptrs: hidden_ptrs[dst_idx].clone(),
                    handoff_tx: HandoffSender::Loopback(stage0_txs[placement.tp_rank].clone()),
                })
            } else {
                None
            };
            let cmd_rx = cmd_rxs[idx].take();
            let handoff_rx = handoff_rxs[idx].take();
            let coord_tx = coord_tx.clone();
            let cfg_clone = cfg.clone();

            let tp2_peer = if parallel.tp_size == 2 && p2p_pairs > 0 {
                let peer_tp = 1 - placement.tp_rank;
                let peer_idx = idx / parallel.tp_size * parallel.tp_size + peer_tp;
                Some(Tp2Peer {
                    context: contexts[peer_idx].clone(),
                    proj_out_ptrs: proj_ptrs[peer_idx],
                    mirror: pair_sum_ptrs[peer_idx],
                    embed_ptr: embed_ptrs[peer_idx],
                    flag_ptr: flag_ptrs[peer_idx],
                })
            } else {
                None
            };

            let tp4_peer = if parallel.tp_size == 4 && p2p_pairs >= 12 {
                let nv_tp = placement.tp_rank ^ 1;
                let pcie_tp = placement.tp_rank ^ 2;
                let nv_idx = placement.pp_rank * parallel.tp_size + nv_tp;
                let pcie_idx = placement.pp_rank * parallel.tp_size + pcie_tp;
                Some(Tp4Peer {
                    nvlink_proj_out_ptrs: proj_ptrs[nv_idx],
                    nvlink_recv_ptrs: pcie_recv_ptrs[nv_idx],
                    nvlink_ctx: Arc::clone(&contexts[nv_idx]),
                    nvlink_embed_ptr: embed_ptrs[nv_idx],
                    nvlink_flag_ptr: flag_ptrs[nv_idx],
                    pcie_pair_sum_ptrs: pair_sum_ptrs[pcie_idx],
                    pcie_recv_ptrs: pcie_recv_ptrs[pcie_idx],
                    pcie_flag_ptr: flag_ptrs[pcie_idx] + 8,
                    pcie_ctx: Arc::clone(&contexts[pcie_idx]),
                })
            } else {
                None
            };

            let mut worker = GpuWorker::new(
                placement.clone(),
                cfg_clone,
                ctx,
                stream,
                nccl,
                weights,
                kv,
                scratch,
                tp2_peer,
                tp4_peer,
                pcie_fences[idx].take(),
                next_peer,
                coord_tx,
                autotuned.clone(),
                tiles.clone(),
                model.trace_origins.get(idx).cloned(),
                fences[idx].take(),
            )?;

            if head_helper && placement.is_last_stage {
                worker.prepare_head(&contexts[idx - 1], autotuned.clone(),
                    model.weights[idx - 1].helper_lm.clone())?;
            }
            if parallel.tp_size == 2 {
                worker.sibling_hidden = hidden_ptrs[idx ^ 1].clone();
                worker.sibling_gate = gate_ptrs[idx ^ 1];
            }
            let network = if let Some(node) = &node {
                Some((
                    node.sockets[idx].try_clone().map_err(|e| e.to_string())?,
                    node.link.clone(),
                ))
            } else {
                None
            };
            let s0_order_tx = stage0_order_txs[idx].take();
            let s0_order_rx = stage0_order_rxs[idx].take();
            let handle = thread::Builder::new()
                .name(format!("gpu-worker-{}", placement.device_id))
                .spawn(move || {
                    if let Some((socket, link)) = network {
                        let errors = worker.coord_tx.clone();
                        if let Err(e) = net::run(worker, cmd_rx, socket, link) {
                            let _ = errors.send(WorkerOutput::Error(e));
                        }
                    } else {
                        worker.run_loop(cmd_rx, handoff_rx, s0_order_tx, s0_order_rx)
                    }
                })
                .map_err(|e| format!("failed to spawn worker thread: {e}"))?;
            handles.push(handle);
        }

        eprintln!(
            "[chug] loaded {} ({}, {} layers, v_stages={}, slots={}, p2p_pairs={}) in {:.2}s",
            cfg.model_type,
            parallel,
            cfg.num_hidden_layers,
            v_stages,
            num_slots,
            p2p_pairs,
            t0.elapsed().as_secs_f64()
        );

        let mut engine = Self {
            boundary: Boundary::Dma,
            plan: KernelPlan { split_head: sharded_head, ..KernelPlan::default() },
            cut_plans: Default::default(),
            model,
            tiles,
            cfg,
            parallel,
            max_seqs,
            max_seq_len,
            kv_tokens,
            max_batch_tokens,
            num_slots,
            active_slots: num_slots,
            head_helper,
            sharded_head,
            peer_only,
            busy_prefill_cap,
            live_target_ms,
            mix_live: std::env::var("CHUG_LIVE_MIX").as_deref() == Ok("1"),
            balance_prefill: std::env::var("CHUG_BALANCE_PREFILL").as_deref() == Ok("1"),
            merge_pairs: std::env::var("CHUG_PP_MERGE").as_deref() == Ok("1"),
            ring_allocated: std::env::var("CHUG_PP_RING").as_deref() == Ok("1"),
            ring: std::env::var("CHUG_PP_RING").as_deref() == Ok("1"),
            overlap: std::env::var("CHUG_PP_OVERLAP").as_deref() != Ok("0"),
            stage0_txs,
            coord_rx,
            handles,
            next_step_id: 0,
        };
        if let Ok(value) = std::env::var("CHUG_KERNELS") {
            engine.set_kernels(&value)?;
        } else if peer_only {
            engine.set_kernels("tree4-ce")?;
        }
        if let Ok(value) = std::env::var("CHUG_BOUNDARY") {
            engine.set_boundary(&value)?;
        }
        Ok(engine)
    }

    /// Change scheduling between completed bursts without reloading weights,
    /// retuning GEMMs, or changing the allocated slot buffers.
    pub fn set_pipeline_schedule(&mut self, slots: usize, overlap: bool) -> Result<(), String> {
        if !(1..=self.num_slots).contains(&slots) {
            return Err(format!(
                "requested {slots} slots, allocated {}",
                self.num_slots
            ));
        }
        self.active_slots = slots;
        self.overlap = overlap;
        Ok(())
    }

    /// Spread prompt work across slots without changing decode batch sizes.
    pub fn set_balance_prefill(&mut self, enabled: bool) {
        self.balance_prefill = enabled;
    }

    /// Toggle the preallocated I/O streams between completed bursts.
    pub fn set_io_ring(&mut self, enabled: bool) -> Result<(), String> {
        if enabled && !self.ring_allocated {
            return Err("set CHUG_PP_RING=1 before loading the engine".into());
        }
        self.ring = enabled;
        Ok(())
    }

    /// Pair adjacent prefill slots for larger decode GEMMs once both finish.
    pub fn set_merge_pairs(&mut self, enabled: bool) {
        self.merge_pairs = enabled;
    }

    /// Select between completed bursts. Graph caches include this choice.
    pub fn set_kernels(&mut self, options: &str) -> Result<(), String> {
        let mut plan = KernelPlan::for_model(options, &self.cfg)?;
        // A sharded head cannot run as one ordinary local projection.
        plan.split_head |= self.sharded_head;
        if self.peer_only && !plan.tree4 {
            return Err("CHUG_TP4_PEER_ONLY requires a tree4 reduction".into());
        }
        if plan.host_embed && self.model.weights[0].host_embed.is_none() {
            return Err("host-embed requires CHUG_HOST_EMBED=compare or 1 at load".into());
        }
        if plan.split_head && !self.head_helper {
            return Err("set CHUG_PP_SPLIT_HEAD=1 before loading for split-head".into());
        }
        if plan.pair_chunks && (self.max_batch_tokens < 64 || self.cfg.head_dim != 128) {
            return Err("paired prefill needs at least 64 rows and head dimension 128".into());
        }
        if plan.requires_unsliced() {
            let tp2 = self.parallel.tp_size == 2 && plan.tp2_prompt();
            let world = self.parallel.tp_size * self.parallel.pp_size;
            if (!tp2 && self.parallel.tp_size != 4)
                || self.model.p2p_pairs != world * (world - 1)
                || self.cfg.hidden_size % 16 != 0
                || self.cfg.head_dim != 128
                || std::env::var("CHUG_TP4_DMA").as_deref() == Ok("1")
                || std::env::var("CHUG_TP_OVERLAP_SLICES").is_ok()
                || self.tiles.read().map_err(|_| "tile schedule poisoned")?.rows > 0
                || (tp2 && self.boundary.layer())
            {
                return Err("overlap requires local TP4 or TP2 prefill, full peer access, HD128 and aligned unsliced projections".into());
            }
        }
        self.plan = plan;
        Ok(())
    }

    pub fn set_boundary(&mut self, name: &str) -> Result<(), String> {
        let mode = match name {
            "dma" => Boundary::Dma,
            "push" => Boundary::Push,
            "local" => Boundary::Local,
            "stream" => Boundary::Stream,
            "layer-local" => Boundary::LayerLocal,
            "layer-stream" => Boundary::LayerStream,
            "cut-auto" => Boundary::CutAuto,
            "cut-local" => Boundary::CutLocal,
            "cut-peer" => Boundary::CutPeer,
            "cut-local-decode" => Boundary::CutLocalDecode,
            "cut-decode" => Boundary::CutDecode,
            _ => return Err(format!("unknown CHUG_BOUNDARY {name}")),
        };
        if mode.layer() && self.parallel.tp_size == 2 && self.plan.tp2_prompt() {
            return Err("TP2 prefill overlap requires unsliced projections".into());
        }
        if mode != Boundary::Dma {
            let world = self.parallel.world_size();
            let layers = mode.layer();
            if mode.cut() {
                crate::kernels::cuda_ffi::Cutlass::load()?;
            }
            if layers
                && (self.parallel.tp_size != 2
                    || self.cfg.intermediate_size / 2 < self.cfg.hidden_size
                    || (self.cfg.num_attention_heads * self.cfg.head_dim / 2) % 32 != 0)
            {
                return Err(
                    "layer mode requires TP2, aligned head width and sufficient gate workspace"
                        .into(),
                );
            }
            if (!layers && self.parallel.pp_size < 2)
                || self.parallel.tp_size > 2
                || self.model.p2p_pairs != world * (world - 1)
                || self.cfg.hidden_size % 64 != 0
                || (self.cfg.intermediate_size / self.parallel.tp_size) % 32 != 0
            {
                return Err(
                    "boundary kernel needs PP, TP1/2, full peer access and aligned dimensions"
                        .into(),
                );
            }
            if matches!(mode, Boundary::Stream | Boundary::LayerStream)
                && self.parallel.tp_size == 2
            {
                let lib = crate::kernels::cuda_ffi::ChugCudaLib::load()?;
                for pair in self
                    .parallel
                    .device_ids
                    .chunks_exact(2)
                    .take(self.parallel.pp_size - usize::from(!layers))
                {
                    if !lib.native_atomics(pair[1], pair[0]) {
                        return Err("streamed TP2 requires native peer atomics".into());
                    }
                }
            }
        }
        self.boundary = mode;
        Ok(())
    }

    pub fn kv_capacity_tokens(&self) -> usize {
        self.kv_tokens.unwrap_or_else(|| self.max_seqs * self.max_seq_len)
    }

    pub fn pipeline_capacity(&self) -> usize {
        self.num_slots
    }

    fn dispatch_stage0(&self, mut meta: MicrobatchMeta) -> Result<(), String> {
        if let Some(tokens)=self.kv_tokens
            && (meta.positions.len()!=meta.n_tokens || meta.seq_ids.len()!=meta.n_tokens
                || meta.positions.iter().zip(&meta.seq_ids).any(|(&pos,&base)|
                    pos as usize>=self.max_seq_len || base as usize + pos as usize >= tokens))
        {
            return Err("KV reservation exceeds token budget".into());
        }
        if meta.boundary == Boundary::CutAuto {
            meta.boundary = *self
                .cut_plans
                .get(&(meta.n_tokens, meta.sample_all_sequential))
                .unwrap_or(&Boundary::Dma);
        }
        for tx in &self.stage0_txs {
            tx.send(WorkerCommand::RunMicrobatch(meta.clone()))
                .map_err(|_| "stage 0 worker channel closed".to_string())?;
        }
        Ok(())
    }

    /// Runs a burst of `prompts`, generating `max_new_tokens` per prompt (greedy).
    ///
    /// With `pp_size > 1` and `prompts.len() >= 2`, splits the burst into
    /// independent microbatches with one in-flight step per slot.
    /// With `prompts.len() == 1` and long prompts, pipelines prefill chunks across stages.
    pub fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<BatchGenerationResult, String> {
        self.run_batch(prompts, max_new_tokens, stop_on_eos, None)
    }

    /// Greedy predictions at fixed prefixes, for comparing numerical variants.
    /// Return the prediction at each step, but use the caller's reference
    /// tokens as the subsequent inputs. A disagreement cannot change the
    /// context seen by later steps. All reference rows have the same length.
    pub fn score_fixed_prefixes(
        &mut self,
        prompts: &[Vec<u32>],
        reference: &[Vec<u32>],
    ) -> Result<BatchGenerationResult, String> {
        let count = reference.first().map_or(0, Vec::len);
        if count == 0
            || reference.len() != prompts.len()
            || reference.iter().any(|row| row.len() != count)
            || reference.iter().flatten().any(|&id| id as usize >= self.cfg.vocab_size)
        {
            return Err("expected equal-length, valid reference rows for all prompts".into());
        }
        self.run_batch(prompts, count, false, Some(reference))
    }

    fn run_batch(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        stop_on_eos: bool,
        reference: Option<&[Vec<u32>]>,
    ) -> Result<BatchGenerationResult, String> {
        let feedback = |request: usize, index: usize, generated: u32| {
            reference.map_or(generated, |rows| rows[request][index])
        };
        let n_reqs = prompts.len();
        if n_reqs == 0 || max_new_tokens==0 {
            return Err("prompts and output limit must be nonempty".into());
        }
        if n_reqs > self.max_seqs {
            return Err(format!(
                "prompts.len()={n_reqs} exceeds engine max_seqs={}",
                self.max_seqs
            ));
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(format!("prompt {i} is empty"));
            }
            if p.iter().any(|&t| t as usize>=self.cfg.vocab_size) {
                return Err(format!("prompt {i} contains a token outside the vocabulary"));
            }
            if p.len().saturating_add(max_new_tokens) > self.max_seq_len {
                return Err(format!(
                    "prompt {i} len={} + max_new_tokens={max_new_tokens} exceeds max_seq_len={}",
                    p.len(),
                    self.max_seq_len
                ));
            }
        }

        let t_start = Instant::now();
        let offsets = self.kv_tokens.map(|tokens|
            arena::offsets(prompts, max_new_tokens, tokens)).transpose()?;
        let kv_index = |r:usize| offsets.as_ref().map_or(r as u32, |o|o[r]);
        let mut output_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); n_reqs];
        let mut first_token_at: Vec<Option<Instant>> = vec![None; n_reqs];
        let mut finished_at: Vec<Option<Instant>> = vec![None; n_reqs];

        // Single-request pipelined prefill fast path (for long prefill on PP>1)
        if n_reqs == 1 && self.parallel.pp_size > 1 && prompts[0].len() >= 512 {
            let prompt = &prompts[0];
            let num_slots = self.active_slots;
            let target_chunk = if let Ok(v) = std::env::var("CHUG_PREFILL_CHUNK") {
                v.parse::<usize>().unwrap_or(256).max(32)
            } else if self.parallel.pp_size >= 4 {
                if prompt.len() <= 1024 {
                    128
                } else if prompt.len() <= 2048 {
                    256
                } else {
                    512
                }
            } else if prompt.len() <= 1024 {
                256
            } else {
                512
            };
            let chunk_size = self.max_batch_tokens.min(target_chunk);
            let mut chunks: VecDeque<MicrobatchMeta> = VecDeque::new();
            let mut pos = 0usize;
            while pos < prompt.len() {
                let end = (pos + chunk_size).min(prompt.len());
                let is_last = end == prompt.len();
                let len = end - pos;
                let step_id = self.next_step_id;
                self.next_step_id += 1;
                chunks.push_back(MicrobatchMeta {
                    slot: 0, // assigned when dispatched
                    step_id,
                    n_tokens: len,
                    token_ids: prompt[pos..end].to_vec(),
                    positions: (pos as u32..end as u32).collect(),
                    seq_ids: vec![0u32; len],
                    sample_indices: if is_last {
                        vec![(len - 1) as u32]
                    } else {
                        Vec::new()
                    },
                    overlap: self.overlap,
                    ring: self.ring,
                    boundary: self.boundary,
                    plan: self.plan,
                    sample_all_sequential: false,
                    v_stage: 0,
                });
                pos = end;
            }

            let mut slot_in_use = vec![false; num_slots];
            let mut pending: Vec<Vec<(usize, Vec<f32>, Vec<u32>)>> = vec![Vec::new(); num_slots];
            let mut chunk_acks = vec![0usize; num_slots];
            let mut first_tok: Option<u32> = None;

            while first_tok.is_none() {
                for slot in 0..num_slots {
                    if !slot_in_use[slot] {
                        if let Some(mut meta) = chunks.pop_front() {
                            meta.slot = slot;
                            self.dispatch_stage0(meta)?;
                            slot_in_use[slot] = true;
                        }
                    }
                }
                match self
                    .coord_rx
                    .recv()
                    .map_err(|_| "worker closed".to_string())?
                {
                    WorkerOutput::Error(e) => return Err(e),
                    WorkerOutput::ChunkDone { slot, .. } => {
                        chunk_acks[slot] += 1;
                        if chunk_acks[slot] == self.parallel.tp_size {
                            chunk_acks[slot] = 0;
                            slot_in_use[slot] = false;
                        }
                    }
                    WorkerOutput::Sampled {
                        slot,
                        tp_rank,
                        vals,
                        ids,
                        ..
                    } => {
                        pending[slot].push((tp_rank, vals, ids));
                        if pending[slot].len() == self.parallel.tp_size {
                            let merged = reduce_argmax(&pending[slot]);
                            pending[slot].clear();
                            slot_in_use[slot] = false;
                            first_tok = Some(merged[0]);
                        }
                    }
                }
            }

            let tok0 = first_tok.unwrap();
            let now = Instant::now();
            first_token_at[0] = Some(now);
            output_tokens[0].push(tok0);
            let mut cur_tok = feedback(0, 0, tok0);
            let mut cur_pos = prompt.len() as u32;
            let mut is_eos = stop_on_eos && self.cfg.eos_token_ids.contains(&cur_tok);

            for index in 1..max_new_tokens {
                if is_eos {
                    break;
                }
                let step_id = self.next_step_id;
                self.next_step_id += 1;
                self.dispatch_stage0(MicrobatchMeta {
                    slot: 0,
                    step_id,
                    n_tokens: 1,
                    token_ids: vec![cur_tok],
                    positions: vec![cur_pos],
                    seq_ids: vec![0],
                    sample_indices: vec![0],
                    overlap: self.overlap,
                    ring: self.ring,
                    boundary: self.boundary,
                    plan: self.plan,
                    sample_all_sequential: true,
                    v_stage: 0,
                })?;
                let mut gathered = Vec::with_capacity(self.parallel.tp_size);
                while gathered.len() < self.parallel.tp_size {
                    match self
                        .coord_rx
                        .recv()
                        .map_err(|_| "worker closed".to_string())?
                    {
                        WorkerOutput::Error(e) => return Err(e),
                        WorkerOutput::Sampled {
                            tp_rank, vals, ids, ..
                        } => gathered.push((tp_rank, vals, ids)),
                        WorkerOutput::ChunkDone { .. } => {}
                    }
                }
                let prediction = reduce_argmax(&gathered)[0];
                cur_tok = feedback(0, index, prediction);
                cur_pos += 1;
                output_tokens[0].push(prediction);
                if stop_on_eos && self.cfg.eos_token_ids.contains(&prediction) {
                    is_eos = true;
                }
            }
            finished_at[0] = Some(Instant::now());

            return Ok(build_result(
                t_start,
                output_tokens,
                first_token_at,
                finished_at,
            ));
        }

        // General multi-request / PP-stage microbatch pipelining path!
        let num_mb = self.active_slots.min(n_reqs).max(1);

        struct MbState {
            slot: usize,
            prefill_chunks: VecDeque<MicrobatchMeta>,
            prefill_sample_reqs: Vec<usize>,
            in_decode: bool,
            active_reqs: Vec<usize>,
            cur_tokens: Vec<u32>,
            cur_positions: Vec<u32>,
            decode_steps_left: usize,
            done: bool,
        }

        let mut mbs: Vec<MbState> = Vec::with_capacity(num_mb);
        let groups = partition_prompts(prompts, num_mb, self.balance_prefill);
        for (slot, req_ids) in groups.into_iter().enumerate() {
            let mut prefill_chunks = VecDeque::new();
            let mut cur_token_ids = Vec::new();
            let mut cur_positions = Vec::new();
            let mut cur_seq_ids = Vec::new();
            let mut cur_sample_indices = Vec::new();
            let mut cur_sample_reqs = Vec::new();

            // Pack prompts into prefill chunks of at most `prefill_chunk_cap` tokens so PP2
            // overlaps stage 0 and stage 1 across more micro-chunks during batched prefill.
            let prefill_chunk_cap = if self.plan.pair_chunks {
                self.max_batch_tokens / 2
            } else if self.parallel.pp_size > 1 && n_reqs >= 16 {
                self.max_batch_tokens.min(1024)
            } else {
                self.max_batch_tokens
            };
            let mut all_sample_reqs = Vec::new();
            for &rid in &req_ids {
                let p = &prompts[rid];
                // An optional greedy cut keeps the GEMM size constant. A prompt
                // may continue in the following chunk with its original KV row.
                if !self.plan.fill_chunks && !cur_token_ids.is_empty()
                    && cur_token_ids.len() + p.len() > prefill_chunk_cap
                {
                    let step_id = self.next_step_id;
                    self.next_step_id += 1;
                    let n_tok = cur_token_ids.len();
                    prefill_chunks.push_back(MicrobatchMeta {
                        slot,
                        step_id,
                        n_tokens: n_tok,
                        token_ids: std::mem::take(&mut cur_token_ids),
                        positions: std::mem::take(&mut cur_positions),
                        seq_ids: std::mem::take(&mut cur_seq_ids),
                        sample_indices: std::mem::take(&mut cur_sample_indices),
                        overlap: self.overlap,
                        ring: self.ring,
                        boundary: self.boundary,
                        plan: self.plan,
                        sample_all_sequential: false,
                        v_stage: 0,
                    });
                    all_sample_reqs.push(std::mem::take(&mut cur_sample_reqs));
                }

                let mut off = 0usize;
                while off < p.len() {
                    let avail = prefill_chunk_cap - cur_token_ids.len();
                    let take = (p.len() - off).min(avail);
                    for j in 0..take {
                        cur_token_ids.push(p[off + j]);
                        cur_positions.push((off + j) as u32);
                        cur_seq_ids.push(kv_index(rid));
                    }
                    off += take;
                    if off == p.len() {
                        cur_sample_indices.push((cur_token_ids.len() - 1) as u32);
                        cur_sample_reqs.push(rid);
                    }
                    if cur_token_ids.len() == prefill_chunk_cap {
                        let step_id = self.next_step_id;
                        self.next_step_id += 1;
                        let n_tok = cur_token_ids.len();
                        prefill_chunks.push_back(MicrobatchMeta {
                            slot,
                            step_id,
                            n_tokens: n_tok,
                            token_ids: std::mem::take(&mut cur_token_ids),
                            positions: std::mem::take(&mut cur_positions),
                            seq_ids: std::mem::take(&mut cur_seq_ids),
                            sample_indices: std::mem::take(&mut cur_sample_indices),
                            overlap: self.overlap,
                            ring: self.ring,
                            boundary: self.boundary,
                            plan: self.plan,
                            sample_all_sequential: false,
                            v_stage: 0,
                        });
                        all_sample_reqs.push(std::mem::take(&mut cur_sample_reqs));
                    }
                }
            }
            if !cur_token_ids.is_empty() {
                let step_id = self.next_step_id;
                self.next_step_id += 1;
                let n_tok = cur_token_ids.len();
                prefill_chunks.push_back(MicrobatchMeta {
                    slot,
                    step_id,
                    n_tokens: n_tok,
                    token_ids: cur_token_ids,
                    positions: cur_positions,
                    seq_ids: cur_seq_ids,
                    sample_indices: cur_sample_indices,
                    overlap: self.overlap,
                    ring: self.ring,
                    boundary: self.boundary,
                    plan: self.plan,
                    sample_all_sequential: false,
                    v_stage: 0,
                });
                all_sample_reqs.push(cur_sample_reqs);
            }

            if self.plan.pair_chunks {
                prefill_chunks = pair_prefills(prefill_chunks);
            }

            // Flatten sample_reqs tracking per chunk by storing in a separate VecDeque?
            // Simpler: store the flattened list and pop `sample_indices.len()` on each Sampled!
            let flat_sample_reqs: Vec<usize> = all_sample_reqs.into_iter().flatten().collect();

            mbs.push(MbState {
                slot,
                prefill_chunks,
                prefill_sample_reqs: flat_sample_reqs,
                in_decode: false,
                active_reqs: Vec::new(),
                cur_tokens: Vec::new(),
                cur_positions: Vec::new(),
                decode_steps_left: max_new_tokens.saturating_sub(1),
                done: false,
            });
        }

        let mut slot_in_use = vec![false; num_mb];
        let mut slot_sample_reqs_cursor = vec![0usize; num_mb];
        let mut pending_sampled: Vec<Vec<(usize, Vec<f32>, Vec<u32>)>> = vec![Vec::new(); num_mb];
        let mut pending_chunk_acks = vec![0usize; num_mb];

        // No KV copy is needed. The sequence IDs still address the same rows.
        let mut waiting = vec![self.merge_pairs && max_new_tokens > 1; num_mb];
        if num_mb % 2 == 1 {
            waiting[num_mb - 1] = false;
        }
        loop {
            for left in (0..num_mb.saturating_sub(1)).step_by(2) {
                if !waiting[left] {
                    continue;
                }
                let right = left + 1;
                if slot_in_use[left]
                    || slot_in_use[right]
                    || !mbs[left].prefill_chunks.is_empty()
                    || !mbs[right].prefill_chunks.is_empty()
                {
                    continue;
                }
                waiting[left] = false;
                waiting[right] = false;
                let (before, after) = mbs.split_at_mut(right);
                let (a, b) = (&mut before[left], &mut after[0]);
                if a.active_reqs.len() + b.active_reqs.len() <= self.max_batch_tokens {
                    a.active_reqs.append(&mut b.active_reqs);
                    a.cur_tokens.append(&mut b.cur_tokens);
                    a.cur_positions.append(&mut b.cur_positions);
                    a.in_decode = !a.active_reqs.is_empty();
                    a.done = !a.in_decode;
                    b.done = true;
                }
            }
            // Dispatch work for any idle slot that isn't done.
            for mb in &mut mbs {
                if mb.done || slot_in_use[mb.slot] {
                    continue;
                }
                if !mb.in_decode {
                    if let Some(meta) = mb.prefill_chunks.pop_front() {
                        self.dispatch_stage0(meta)?;
                        slot_in_use[mb.slot] = true;
                    } else if mb.decode_steps_left == 0 || mb.active_reqs.is_empty() {
                        mb.done = true;
                    } else {
                        mb.in_decode = true;
                    }
                }
                if mb.in_decode && !mb.done && !slot_in_use[mb.slot] && !waiting[mb.slot] {
                    if mb.decode_steps_left == 0 || mb.active_reqs.is_empty() {
                        mb.done = true;
                        continue;
                    }
                    let n = mb.active_reqs.len();
                    let step_id = self.next_step_id;
                    self.next_step_id += 1;
                    let meta = MicrobatchMeta {
                        slot: mb.slot,
                        step_id,
                        n_tokens: n,
                        token_ids: mb.cur_tokens.clone(),
                        positions: mb.cur_positions.clone(),
                        seq_ids: mb.active_reqs.iter().map(|&r| kv_index(r)).collect(),
                        sample_indices: (0..n as u32).collect(),
                        overlap: self.overlap,
                        ring: self.ring,
                        boundary: self.boundary,
                        plan: self.plan,
                        sample_all_sequential: true,
                        v_stage: 0,
                    };
                    self.dispatch_stage0(meta)?;
                    slot_in_use[mb.slot] = true;
                }
            }

            if mbs.iter().all(|mb| mb.done) && slot_in_use.iter().all(|&u| !u) {
                break;
            }

            // Wait for the next completion message from the last stage.
            match self
                .coord_rx
                .recv()
                .map_err(|_| "worker closed".to_string())?
            {
                WorkerOutput::Error(e) => return Err(e),
                WorkerOutput::ChunkDone { slot, .. } => {
                    pending_chunk_acks[slot] += 1;
                    if pending_chunk_acks[slot] == self.parallel.tp_size {
                        pending_chunk_acks[slot] = 0;
                        slot_in_use[slot] = false;
                    }
                }
                WorkerOutput::Sampled {
                    slot,
                    tp_rank,
                    vals,
                    ids,
                    ..
                } => {
                    pending_sampled[slot].push((tp_rank, vals, ids));
                    if pending_sampled[slot].len() == self.parallel.tp_size {
                        let next_toks = reduce_argmax(&pending_sampled[slot]);
                        pending_sampled[slot].clear();
                        slot_in_use[slot] = false;
                        let now = Instant::now();

                        let mb = &mut mbs[slot];
                        if !mb.in_decode {
                            // Prefill chunk finished sampling `next_toks.len()` prompts.
                            let start = slot_sample_reqs_cursor[slot];
                            let end = start + next_toks.len();
                            slot_sample_reqs_cursor[slot] = end;
                            for (&rid, &tok) in
                                mb.prefill_sample_reqs[start..end].iter().zip(&next_toks)
                            {
                                first_token_at[rid] = Some(now);
                                output_tokens[rid].push(tok);
                                let is_eos = stop_on_eos && self.cfg.eos_token_ids.contains(&tok);
                                if max_new_tokens == 1 || is_eos {
                                    finished_at[rid] = Some(now);
                                } else {
                                    mb.active_reqs.push(rid);
                                    mb.cur_tokens.push(feedback(rid, 0, tok));
                                    mb.cur_positions.push(prompts[rid].len() as u32);
                                }
                            }
                            if mb.prefill_chunks.is_empty() {
                                if mb.decode_steps_left == 0 || mb.active_reqs.is_empty() {
                                    mb.done = true;
                                } else {
                                    mb.in_decode = true;
                                }
                            }
                        } else {
                            // Decode step finished for `mb.active_reqs`.
                            mb.decode_steps_left -= 1;
                            let mut next_active = Vec::with_capacity(mb.active_reqs.len());
                            let mut next_cur_tokens = Vec::with_capacity(mb.active_reqs.len());
                            let mut next_cur_positions = Vec::with_capacity(mb.active_reqs.len());
                            for ((&rid, &pos), &tok) in
                                mb.active_reqs.iter().zip(&mb.cur_positions).zip(&next_toks)
                            {
                                output_tokens[rid].push(tok);
                                let is_eos = stop_on_eos && self.cfg.eos_token_ids.contains(&tok);
                                if mb.decode_steps_left == 0 || is_eos {
                                    finished_at[rid] = Some(now);
                                } else {
                                    next_active.push(rid);
                                    let index = output_tokens[rid].len() - 1;
                                    next_cur_tokens.push(feedback(rid, index, tok));
                                    next_cur_positions.push(pos + 1);
                                }
                            }
                            mb.active_reqs = next_active;
                            mb.cur_tokens = next_cur_tokens;
                            mb.cur_positions = next_cur_positions;
                            if mb.decode_steps_left == 0 || mb.active_reqs.is_empty() {
                                mb.done = true;
                            }
                        }
                    }
                }
            }
        }

        Ok(build_result(
            t_start,
            output_tokens,
            first_token_at,
            finished_at,
        ))
    }

    /// Dispatches a `k`-token speculative verification forward pass on `seq_id = 0`
    /// using the given pipeline `slot` without waiting for completion.
    pub fn spec_verify_dispatch(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: u32,
    ) -> Result<(), String> {
        let k = tokens.len();
        if k == 0 || k > self.max_batch_tokens {
            return Err(format!("invalid spec verify k={k}"));
        }
        let step_id = self.next_step_id;
        self.next_step_id += 1;
        self.dispatch_stage0(MicrobatchMeta {
            slot,
            step_id,
            n_tokens: k,
            token_ids: tokens.to_vec(),
            positions: (start_pos..start_pos + k as u32).collect(),
            seq_ids: vec![0u32; k],
            sample_indices: (0..k as u32).collect(),
            overlap: self.overlap,
            ring: self.ring,
            boundary: self.boundary,
            plan: self.plan,
            sample_all_sequential: true,
            v_stage: 0,
        })
    }

    /// Receives the next completed speculative verification step from the last stage.
    pub fn spec_verify_recv(&mut self) -> Result<(usize, Vec<u32>), String> {
        let mut gathered = Vec::with_capacity(self.parallel.tp_size);
        let mut recv_slot = 0usize;
        while gathered.len() < self.parallel.tp_size {
            match self
                .coord_rx
                .recv()
                .map_err(|_| "worker closed".to_string())?
            {
                WorkerOutput::Error(e) => return Err(e),
                WorkerOutput::Sampled {
                    slot,
                    tp_rank,
                    vals,
                    ids,
                    ..
                } => {
                    recv_slot = slot;
                    gathered.push((tp_rank, vals, ids));
                }
                WorkerOutput::ChunkDone { .. } => {}
            }
        }
        Ok((recv_slot, reduce_argmax(&gathered)))
    }

    /// Runs a single `k`-token speculative verification forward pass on `seq_id = 0`
    /// starting at `start_pos`, returning `k` greedy next-token predictions.
    pub fn spec_verify_step(&mut self, tokens: &[u32], start_pos: u32) -> Result<Vec<u32>, String> {
        self.spec_verify_dispatch(0, tokens, start_pos)?;
        let (_, preds) = self.spec_verify_recv()?;
        Ok(preds)
    }

    /// Measures per-step verification latency (ms) for `k` tokens in parallel at `C=1`,
    /// capturing CUDA Graphs during warmup so each `k` reflects steady-state decode speed.
    pub fn spec_verify_roofline(
        &mut self,
        prompt: &[u32],
        k_values: &[usize],
        reps: usize,
    ) -> Result<Vec<(usize, f64)>, String> {
        let _ = self.generate_batch(&[prompt.to_vec()], 1, false)?;
        let base_pos = prompt.len() as u32;
        let mut out = Vec::with_capacity(k_values.len());
        for &k in k_values {
            let dummy = vec![prompt[0]; k];
            // 3 warmup steps: 1st warms kernels, 2nd captures CUDA Graph, 3rd warms replay.
            for _ in 0..3 {
                let _ = self.spec_verify_step(&dummy, base_pos)?;
            }
            let t0 = Instant::now();
            for _ in 0..reps {
                let _ = self.spec_verify_step(&dummy, base_pos)?;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (reps as f64);
            out.push((k, ms));
        }
        Ok(out)
    }

    /// Lossless greedy n-gram / prompt-lookup speculative decoding at `C=1`.
    /// Returns `(output_tokens, verify_steps, mean_accepted, decode_elapsed_s, decode_tok_s)`.
    pub fn generate_speculative_ngram(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        draft_k: usize,
        ngram: usize,
    ) -> Result<(Vec<u32>, usize, f64, f64, f64), String> {
        let pre = self.generate_batch(&[prompt.to_vec()], 1, false)?;
        let tok0 = pre.output_tokens[0][0];
        let mut output = Vec::with_capacity(max_new_tokens);
        output.push(tok0);
        if max_new_tokens <= 1 {
            return Ok((output, 0, 1.0, 0.0, 0.0));
        }
        let mut history = Vec::with_capacity(prompt.len() + max_new_tokens);
        history.extend_from_slice(prompt);
        history.push(tok0);

        let mut cur_tok = tok0;
        let mut cur_pos = prompt.len() as u32;
        let mut steps = 0usize;
        let t_dec = Instant::now();

        while output.len() < max_new_tokens {
            let remaining = max_new_tokens - output.len();
            let max_draft = draft_k.min(remaining.saturating_sub(1));
            let mut draft = Vec::new();
            if max_draft > 0 {
                'search: for n in [ngram, 2] {
                    if n == 0 || history.len() <= n {
                        continue;
                    }
                    let needle = &history[history.len() - n..];
                    // Scan backwards for most recent matching n-gram in history.
                    for start in (0..history.len() - n).rev() {
                        if &history[start..start + n] == needle {
                            let avail = (history.len() - (start + n)).min(max_draft);
                            if avail > 0 {
                                draft.extend_from_slice(&history[start + n..start + n + avail]);
                                break 'search;
                            }
                        }
                    }
                }
            }

            let mut verify_in = Vec::with_capacity(1 + draft.len());
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&draft);
            let preds = self.spec_verify_step(&verify_in, cur_pos)?;
            steps += 1;

            let mut accepted = 0usize;
            for (i, &d_tok) in draft.iter().enumerate() {
                if preds[i] == d_tok {
                    output.push(d_tok);
                    history.push(d_tok);
                    accepted += 1;
                    if output.len() >= max_new_tokens {
                        break;
                    }
                } else {
                    output.push(preds[i]);
                    history.push(preds[i]);
                    accepted += 1;
                    break;
                }
            }
            if accepted == draft.len() && output.len() < max_new_tokens {
                let bonus = preds[draft.len()];
                output.push(bonus);
                history.push(bonus);
                accepted += 1;
            }
            cur_pos += accepted as u32;
            cur_tok = *output.last().unwrap();
        }

        let elapsed = t_dec.elapsed().as_secs_f64();
        let gen_toks = output.len().saturating_sub(1);
        let mean_acc = gen_toks as f64 / (steps.max(1) as f64);
        let tok_s = gen_toks as f64 / elapsed.max(1e-9);
        Ok((output, steps, mean_acc, elapsed, tok_s))
    }

    /// Standard lossless greedy speculative decoding using a separate draft `PipelineEngine`
    /// (e.g. Qwen3-0.6B on GPU 0 drafting for Qwen3-32B on TP2+PP2 / PP4 / TP4).
    /// Returns `(output_tokens, verify_steps, mean_accepted, draft_s, verify_s, total_s, tok_s)`.
    pub fn generate_speculative_draft(
        &mut self,
        draft: &mut PipelineEngine,
        prompt: &[u32],
        max_new_tokens: usize,
        draft_k: usize,
    ) -> Result<(Vec<u32>, usize, f64, f64, f64, f64, f64), String> {
        let pre = self.generate_batch(&[prompt.to_vec()], 1, false)?;
        let _ = draft.generate_batch(&[prompt.to_vec()], 1, false)?;
        let tok0 = pre.output_tokens[0][0];

        let mut output = Vec::with_capacity(max_new_tokens);
        output.push(tok0);
        if max_new_tokens <= 1 {
            return Ok((output, 0, 1.0, 0.0, 0.0, 0.0, 0.0));
        }

        let mut seq = Vec::with_capacity(prompt.len() + max_new_tokens);
        seq.extend_from_slice(prompt);
        seq.push(tok0);
        let mut draft_synced = prompt.len();

        let mut steps = 0usize;
        let mut draft_s = 0.0f64;
        let mut verify_s = 0.0f64;
        let t_total = Instant::now();

        while output.len() < max_new_tokens {
            let remaining = max_new_tokens - output.len();
            let k = draft_k.min(remaining.saturating_sub(1));
            let cur_len = seq.len();
            let cur_pos = (cur_len - 1) as u32;
            let cur_tok = seq[cur_len - 1];

            // 1. Draft `k` tokens on the draft model, syncing any unsynced confirmed tokens.
            let td = Instant::now();
            let mut drafted = Vec::with_capacity(k);
            if k > 0 {
                let unsynced = &seq[draft_synced..cur_len];
                let preds = draft.spec_verify_step(unsynced, draft_synced as u32)?;
                let mut next_d = *preds.last().unwrap();
                drafted.push(next_d);
                for j in 1..k {
                    let p = draft.spec_verify_step(&[next_d], (cur_len + j - 1) as u32)?;
                    next_d = p[0];
                    drafted.push(next_d);
                }
            }
            draft_s += td.elapsed().as_secs_f64();

            // 2. Verify `[cur_tok, drafted...]` in one forward pass on target.
            let tv = Instant::now();
            let mut verify_in = Vec::with_capacity(1 + drafted.len());
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&drafted);
            let preds = self.spec_verify_step(&verify_in, cur_pos)?;
            verify_s += tv.elapsed().as_secs_f64();
            steps += 1;

            // 3. Lossless greedy acceptance + bonus token.
            let mut matched = 0usize;
            for (i, &d_tok) in drafted.iter().enumerate() {
                if preds[i] == d_tok {
                    output.push(d_tok);
                    seq.push(d_tok);
                    matched += 1;
                    if output.len() >= max_new_tokens {
                        break;
                    }
                } else {
                    output.push(preds[i]);
                    seq.push(preds[i]);
                    break;
                }
            }
            if matched == drafted.len() && output.len() < max_new_tokens {
                let bonus = preds[drafted.len()];
                output.push(bonus);
                seq.push(bonus);
            }
            if k > 0 {
                draft_synced = (cur_len + matched.min(k - 1)).min(seq.len() - 1);
            }
        }

        let total_s = t_total.elapsed().as_secs_f64();
        let gen_toks = output.len().saturating_sub(1);
        let mean_acc = gen_toks as f64 / (steps.max(1) as f64);
        let tok_s = gen_toks as f64 / total_s.max(1e-9);
        Ok((output, steps, mean_acc, draft_s, verify_s, total_s, tok_s))
    }

    /// Multi-Wave Pipelined Speculative PP (`2` waves in flight at `C=1` on `PP >= 2`):
    /// While Wave 1 (`slot 0`) verifies on downstream stages, GPU 0 drafts Wave 2 along
    /// Wave 1's draft continuation and dispatches Wave 2 (`slot 1`) onto Stage 0 immediately!
    /// On full acceptance + bonus match, Wave 2 is already halfway through the pipeline.
    /// Returns `(output_tokens, waves_committed, wave2_hits, wave2_launched, mean_accepted, total_s, tok_s)`.
    pub fn generate_speculative_pipelined(
        &mut self,
        draft: &mut PipelineEngine,
        prompt: &[u32],
        max_new_tokens: usize,
        draft_k: usize,
    ) -> Result<(Vec<u32>, usize, usize, usize, f64, f64, f64), String> {
        if self.active_slots < 2 || draft_k == 0 {
            let (out, steps, acc, _, _, tot, toks) =
                self.generate_speculative_draft(draft, prompt, max_new_tokens, draft_k)?;
            return Ok((out, steps, 0, 0, acc, tot, toks));
        }

        let pre = self.generate_batch(&[prompt.to_vec()], 1, false)?;
        let _ = draft.generate_batch(&[prompt.to_vec()], 1, false)?;
        let tok0 = pre.output_tokens[0][0];

        let mut output = Vec::with_capacity(max_new_tokens);
        output.push(tok0);
        if max_new_tokens <= 1 {
            return Ok((output, 0, 0, 0, 1.0, 0.0, 0.0));
        }

        let mut seq = Vec::with_capacity(prompt.len() + max_new_tokens);
        seq.extend_from_slice(prompt);
        seq.push(tok0);
        let mut draft_synced = prompt.len();

        let mut waves_committed = 0usize;
        let mut wave2_hits = 0usize;
        let mut wave2_launched = 0usize;
        let t_total = Instant::now();

        // Helper: draft `n` tokens from `draft` starting after `tail` (given `synced` KV pos).
        struct InFlightWave {
            slot: usize,
            start_pos: u32,
            input_tokens: Vec<u32>, // [cur_tok, d_1, ..., d_k]
            draft_synced_after_k: usize,
        }

        let mut pending: VecDeque<InFlightWave> = VecDeque::new();
        let mut next_slot = 0usize;

        while output.len() < max_new_tokens {
            // Ensure Wave 1 is in flight.
            if pending.is_empty() {
                let remaining = max_new_tokens - output.len();
                let k = draft_k.min(remaining.saturating_sub(1));
                let cur_len = seq.len();
                let cur_pos = (cur_len - 1) as u32;
                let cur_tok = seq[cur_len - 1];

                let mut verify_in = Vec::with_capacity(1 + k);
                verify_in.push(cur_tok);
                if k > 0 {
                    let unsynced = &seq[draft_synced..cur_len];
                    let preds = draft.spec_verify_step(unsynced, draft_synced as u32)?;
                    let mut next_d = *preds.last().unwrap();
                    verify_in.push(next_d);
                    for j in 1..k {
                        let p = draft.spec_verify_step(&[next_d], (cur_len + j - 1) as u32)?;
                        next_d = p[0];
                        verify_in.push(next_d);
                    }
                    draft_synced = cur_len + k - 1;
                }
                let slot = next_slot;
                next_slot = (next_slot + 1) % 2;
                self.spec_verify_dispatch(slot, &verify_in, cur_pos)?;
                pending.push_back(InFlightWave {
                    slot,
                    start_pos: cur_pos,
                    input_tokens: verify_in,
                    draft_synced_after_k: draft_synced,
                });
            }

            // Speculatively launch Wave 2 onto Stage 0 while Wave 1 traverses Stage 1!
            if pending.len() == 1 {
                let w1 = pending.front().unwrap();
                let w1_k = w1.input_tokens.len() - 1;
                let projected_out = output.len() + w1_k + 1;
                if w1_k > 0 && projected_out < max_new_tokens {
                    let w2_remaining = max_new_tokens - projected_out;
                    let k2 = draft_k.min(w2_remaining.saturating_sub(1));
                    let w1_end_pos = w1.start_pos + w1_k as u32; // pos of d_k
                    let d_k = *w1.input_tokens.last().unwrap();

                    // Draft `e_0` (predicted bonus token after d_k) + `e_1..e_{k2}` on GPU 0
                    // while Wave 1 is executing on Stage 1!
                    let p0 = draft.spec_verify_step(&[d_k], w1_end_pos)?;
                    let mut next_e = p0[0];
                    let mut w2_in = Vec::with_capacity(1 + k2);
                    w2_in.push(next_e);
                    for j in 0..k2 {
                        let p = draft.spec_verify_step(&[next_e], w1_end_pos + 1 + j as u32)?;
                        next_e = p[0];
                        w2_in.push(next_e);
                    }
                    let slot = next_slot;
                    next_slot = (next_slot + 1) % 2;
                    self.spec_verify_dispatch(slot, &w2_in, w1_end_pos + 1)?;
                    wave2_launched += 1;
                    pending.push_back(InFlightWave {
                        slot,
                        start_pos: w1_end_pos + 1,
                        input_tokens: w2_in,
                        draft_synced_after_k: (w1_end_pos as usize) + 1 + k2,
                    });
                }
            }

            // Receive Wave 1's verification result from the last stage.
            let w1 = pending.pop_front().unwrap();
            let (recv_slot, preds) = self.spec_verify_recv()?;
            if recv_slot != w1.slot {
                return Err(format!(
                    "out-of-order wave completion: expected slot {}, got {}",
                    w1.slot, recv_slot
                ));
            }
            waves_committed += 1;

            let drafted = &w1.input_tokens[1..];
            let k1 = drafted.len();
            let cur_len = seq.len();
            let mut matched = 0usize;
            for (i, &d_tok) in drafted.iter().enumerate() {
                if preds[i] == d_tok {
                    output.push(d_tok);
                    seq.push(d_tok);
                    matched += 1;
                    if output.len() >= max_new_tokens {
                        break;
                    }
                } else {
                    output.push(preds[i]);
                    seq.push(preds[i]);
                    break;
                }
            }
            let mut bonus_tok = None;
            if matched == k1 && output.len() < max_new_tokens {
                let bonus = preds[k1];
                output.push(bonus);
                seq.push(bonus);
                bonus_tok = Some(bonus);
            }

            // Check if speculative Wave 2 is valid (all k1 matched AND bonus == w2.input_tokens[0])!
            if let Some(w2) = pending.front() {
                let w2_valid = matched == k1
                    && bonus_tok == Some(w2.input_tokens[0])
                    && output.len() < max_new_tokens;
                if w2_valid {
                    wave2_hits += 1;
                    draft_synced = w2.draft_synced_after_k.min(seq.len() - 1 + w2.input_tokens.len());
                } else {
                    // Drain and discard invalid Wave 2 so its slot & stream are clean.
                    let discarded = pending.pop_front().unwrap();
                    let (d_slot, _) = self.spec_verify_recv()?;
                    if d_slot != discarded.slot {
                        return Err("unexpected slot during wave2 discard".into());
                    }
                    draft_synced = if k1 > 0 {
                        (cur_len + matched.min(k1 - 1)).min(seq.len() - 1)
                    } else {
                        seq.len() - 1
                    };
                }
            } else {
                draft_synced = if k1 > 0 {
                    (cur_len + matched.min(k1 - 1)).min(seq.len() - 1)
                } else {
                    seq.len() - 1
                };
            }
        }

        // Drain any remaining speculative wave if we hit `max_new_tokens` cleanly.
        while let Some(rem) = pending.pop_front() {
            let (d_slot, _) = self.spec_verify_recv()?;
            if d_slot != rem.slot {
                return Err("unexpected slot during final drain".into());
            }
        }

        let total_s = t_total.elapsed().as_secs_f64();
        let gen_toks = output.len().saturating_sub(1);
        let mean_acc = gen_toks as f64 / (waves_committed.max(1) as f64);
        let tok_s = gen_toks as f64 / total_s.max(1e-9);
        Ok((
            output,
            waves_committed,
            wave2_hits,
            wave2_launched,
            mean_acc,
            total_s,
            tok_s,
        ))
    }
}

impl Drop for PipelineEngine {
    fn drop(&mut self) {
        for tx in &self.stage0_txs {
            let _ = tx.send(WorkerCommand::Shutdown);
        }
        // Drop senders so downstream channels close cleanly.
        self.stage0_txs.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn reduce_argmax(shards: &[(usize, Vec<f32>, Vec<u32>)]) -> Vec<u32> {
    let n = shards[0].1.len();
    let mut best_val = vec![f32::NEG_INFINITY; n];
    let mut best_id = vec![u32::MAX; n];
    for (_, vals, ids) in shards {
        for i in 0..n {
            if vals[i] > best_val[i] || (vals[i] == best_val[i] && ids[i] < best_id[i]) {
                best_val[i] = vals[i];
                best_id[i] = ids[i];
            }
        }
    }
    best_id
}

fn build_result(
    t_start: Instant,
    output_tokens: Vec<Vec<u32>>,
    first_token_at: Vec<Option<Instant>>,
    finished_at: Vec<Option<Instant>>,
) -> BatchGenerationResult {
    let total_elapsed_s = t_start.elapsed().as_secs_f64();
    let n = output_tokens.len();
    let mut ttft_ms = Vec::with_capacity(n);
    let mut tpot_ms = Vec::with_capacity(n);
    let mut e2e_ms = Vec::with_capacity(n);
    let mut total_output_tokens = 0usize;

    for i in 0..n {
        let out_len = output_tokens[i].len();
        total_output_tokens += out_len;
        let t1 = first_token_at[i].unwrap_or(t_start);
        let t_end = finished_at[i].unwrap_or(t1);
        let ttft = t1.duration_since(t_start).as_secs_f64() * 1000.0;
        let e2e = t_end.duration_since(t_start).as_secs_f64() * 1000.0;
        let tpot = if out_len > 1 {
            t_end.duration_since(t1).as_secs_f64() * 1000.0 / ((out_len - 1) as f64)
        } else {
            0.0
        };
        ttft_ms.push(ttft);
        tpot_ms.push(tpot);
        e2e_ms.push(e2e);
    }

    let aggregate_output_tok_s = (total_output_tokens as f64) / total_elapsed_s;
    BatchGenerationResult {
        output_tokens,
        ttft_ms,
        tpot_ms,
        e2e_ms,
        total_elapsed_s,
        total_output_tokens,
        aggregate_output_tok_s,
    }
}

/// Minimize the largest per-stage linear weight scan. Each extra layer
/// costs the same, so place it on the currently lightest stage. A vocabulary
/// lookup touches a single row per token, unlike the full output projection.
fn distribute_layers(stages: usize, layers: usize, layer: usize, head: usize) -> Vec<usize> {
    if layers < stages || stages == 0 {
        return vec![];
    }
    let mut counts = vec![1; stages];
    for _ in stages..layers {
        let next = (0..stages)
            .min_by_key(|&i| counts[i] * layer + if i + 1 == stages { head } else { 0 })
            .unwrap();
        counts[next] += 1;
    }
    counts
}

fn tune_rows(max_rows: usize, extend: bool) -> Vec<usize> {
    let mut widths: Vec<_> = [
        8usize, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512,
    ].into_iter().filter(|&n|n<=max_rows).collect();
    if extend {
        let mut n=max_rows;
        while n>512 {
            widths.push(n);
            n/=2;
        }
    }
    widths
}

/// Group consecutive logical chunks for a TP pass, preserving their row
/// counts and the order of sampled requests. The physical token capacity
/// bounds the sum. Leave odd and small padded-GEMM chunks on the old path.
fn pair_prefills(mut chunks: VecDeque<MicrobatchMeta>) -> VecDeque<MicrobatchMeta> {
    let eligible = |m: usize| m >= 128 || (m >= 32 && m.is_multiple_of(8));
    let mut out = VecDeque::new();
    while let Some(mut a) = chunks.pop_front() {
        if eligible(a.n_tokens) && chunks.front().is_some_and(|b| eligible(b.n_tokens)) {
            let b = chunks.pop_front().unwrap();
            let split = a.n_tokens;
            a.plan.split = split;
            a.n_tokens += b.n_tokens;
            a.token_ids.extend(b.token_ids);
            a.positions.extend(b.positions);
            a.seq_ids.extend(b.seq_ids);
            a.sample_indices.extend(b.sample_indices.into_iter().map(|i| i + split as u32));
        }
        out.push_back(a);
    }
    out
}

fn partition_prompts(prompts: &[Vec<u32>], slots: usize, balance: bool) -> Vec<Vec<usize>> {
    let count = prompts.len();
    let limit = |i| count / slots + usize::from(i < count % slots);
    let mut groups: Vec<Vec<usize>> = (0..slots).map(|i| Vec::with_capacity(limit(i))).collect();
    if balance && slots > 1 && prompts.iter().any(|p| p.len() != prompts[0].len()) {
        // Longest first, using token count as a proxy for prefill cost.
        // Sequence IDs still index the original KV rows and result vectors.
        let mut ids: Vec<_> = (0..count).collect();
        ids.sort_by_key(|&i| std::cmp::Reverse(prompts[i].len()));
        let mut loads = vec![0usize; slots];
        for id in ids {
            let slot = (0..slots)
                .filter(|&i| groups[i].len() < limit(i))
                .min_by_key(|&i| loads[i])
                .unwrap();
            loads[slot] += prompts[id].len();
            groups[slot].push(id);
        }
        // Assignment and service order solve different problems. Short
        // requests should not sit behind every long prompt in their slot.
        for group in &mut groups {
            group.sort_by_key(|&id| prompts[id].len());
        }
    } else {
        let mut ids = 0..count;
        for (i, group) in groups.iter_mut().enumerate() {
            group.extend(ids.by_ref().take(limit(i)));
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(n: usize, start: usize, samples: Vec<u32>) -> MicrobatchMeta {
        MicrobatchMeta {
            slot: 0,
            step_id: start,
            n_tokens: n,
            token_ids: (start as u32..(start+n) as u32).collect(),
            positions: (start as u32..(start+n) as u32).collect(),
            seq_ids: vec![7; n],
            sample_indices: samples,
            sample_all_sequential: false,
            overlap: false,
            ring: false,
            boundary: Boundary::Dma,
            plan: KernelPlan::parse("paired").unwrap(),
            v_stage: 0,
        }
    }

    #[test]
    fn extra_plans_fit_the_allocated_rows() {
        for max in [7,128,511,512,513,1089,1536,2048,4097] {
            let normal=tune_rows(max,false);
            let wide=tune_rows(max,true);
            assert!(wide.starts_with(&normal));
            assert!(wide.iter().all(|&m|m<=max));
            assert_eq!(wide.iter().filter(|&&m|m>512).count(),wide.len()-normal.len());
        }
        assert!(tune_rows(1536,true).ends_with(&[1536,768]));
    }

    #[test]
    fn pairing_preserves_continuations_sample_order_and_tails() {
        let chunks = pair_prefills(VecDeque::from([
            chunk(128, 0, vec![]),
            chunk(160, 128, vec![31,159]),
            chunk(41, 288, vec![40]),
            chunk(40, 329, vec![39]),
            chunk(48, 369, vec![47]),
            chunk(32, 417, vec![31]),
        ]));
        let shapes: Vec<_> = chunks.iter().map(|m| (m.n_tokens,m.plan.split)).collect();
        assert_eq!(shapes, [(288,128), (41,0), (88,40), (32,0)]);
        assert_eq!(chunks[0].sample_indices, [159,287]);
        assert_eq!(chunks[2].sample_indices, [39,87]);
        let ids: Vec<_> = chunks.iter().flat_map(|m| m.token_ids.iter().copied()).collect();
        assert_eq!(ids, (0..449).collect::<Vec<_>>());
        for m in chunks {
            assert_eq!(m.positions,m.token_ids);
            assert_eq!(m.seq_ids, vec![7;m.n_tokens]);
        }
    }

    #[test]
    fn distribute_whole_layers_by_projection_size() {
        assert_eq!(distribute_layers(2, 12, 8, 14), [7, 5]);
        assert_eq!(distribute_layers(4, 16, 8, 14), [5, 4, 4, 3]);
        assert_eq!(distribute_layers(3, 18, 10, 3), [6, 6, 6]);
        assert_eq!(distribute_layers(3, 5, 10, 500), [2, 2, 1]);
        assert_eq!(distribute_layers(1, 4, 1, 8), [4]);
        assert!(distribute_layers(4, 2, 10, 0).is_empty());
    }

    #[test]
    fn balance_preserves_sequence_ids_and_slot_sizes() {
        let prompts = vec![vec![0; 2], vec![0; 2], vec![0; 8], vec![0; 8], vec![0; 1]];
        assert_eq!(
            partition_prompts(&prompts, 2, false),
            [vec![0, 1, 2], vec![3, 4]]
        );
        assert_eq!(
            partition_prompts(&prompts, 2, true),
            [vec![4, 0, 2], vec![1, 3]]
        );
    }
}
