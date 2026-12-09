//! Multi-GPU TP+PP pipelined inference coordinator.
//!
//! Spawns 1 dedicated OS thread per GPU and drives 2-microbatch ping-pong
//! pipelining across PP stages with double-buffered P2P hidden-state transfers
//! and vocab-parallel argmax sampling.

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
    GpuWorker, MicrobatchMeta, NextStagePeer, StageHandoff, Tp2Peer, Tp4Peer, WorkerCommand,
    WorkerOutput,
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

pub struct PipelineEngine {
    pub cfg: ModelConfig,
    pub parallel: ParallelConfig,
    pub max_seqs: usize,
    pub max_seq_len: usize,
    pub max_batch_tokens: usize,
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
        let t0 = Instant::now();
        let cfg = ModelConfig::from_dir(model_dir)?;
        cfg.validate_tp(parallel.tp_size)?;
        let placements = parallel.placements(cfg.num_hidden_layers);
        let store = Arc::new(SafetensorsStore::open(model_dir)?);

        // 1. Create CUDA contexts and non-blocking streams for all participating GPUs.
        let mut contexts = Vec::with_capacity(placements.len());
        let mut streams = Vec::with_capacity(placements.len());
        for p in &placements {
            let ctx = CudaContext::new(p.device_id as usize)
                .map_err(|e| format!("CudaContext::new({}) failed: {e}", p.device_id))?;
            let stream = ctx
                .new_stream()
                .map_err(|e| format!("CudaContext::new_stream({}) failed: {e}", p.device_id))?;
            contexts.push(ctx);
            streams.push(stream);
        }

        // 2. Enable P2P access across all capable GPU pairs (NVLink + PCIe).
        let p2p_pairs = enable_all_peer_access(&contexts)
            .map_err(|e| format!("enable_all_peer_access failed: {e}"))?;

        // 3. Initialize one NCCL communicator per PP stage (skip for TP2 when P2P NVLink handles all-reduce, saving ~300 MiB/GPU).
        let need_nccl = parallel.tp_size > 1 && !(parallel.tp_size == 2 && p2p_pairs > 0);
        let mut stage_nccls: Vec<Vec<Option<NcclComm>>> = Vec::with_capacity(parallel.pp_size);
        for pp_rank in 0..parallel.pp_size {
            if need_nccl {
                let devs = parallel.stage_devices(pp_rank);
                let comms = NcclComm::init_all(devs)
                    .map_err(|e| format!("NcclComm::init_all(stage {pp_rank}, {devs:?}): {e}"))?;
                stage_nccls.push(comms.into_iter().map(Some).collect());
            } else {
                stage_nccls.push((0..parallel.tp_size).map(|_| None).collect());
            }
        }

        // 4. Load sharded weights, KV caches, and scratch buffers in parallel across GPUs.
        let max_sample_seqs = max_seqs.next_multiple_of(16).max(16);
        let loaded: Vec<Result<(StageWeights, StageKvCache, ScratchBuffers), String>> =
            thread::scope(|s| {
                let mut tasks = Vec::with_capacity(placements.len());
                for (idx, placement) in placements.iter().enumerate() {
                    let store = Arc::clone(&store);
                    let cfg = cfg.clone();
                    let placement = placement.clone();
                    let ctx = Arc::clone(&contexts[idx]);
                    let stream = Arc::clone(&streams[idx]);
                    tasks.push(s.spawn(move || {
                        ctx.bind_to_thread()
                            .map_err(|e| format!("gpu {} bind: {e}", placement.device_id))?;
                        let weights = StageWeights::load(&store, &cfg, &placement, &stream)?;
                        let kv = StageKvCache::new(&cfg, &placement, max_seqs, max_seq_len, &stream)?;
                        let scratch = ScratchBuffers::new(
                            &cfg,
                            &placement,
                            max_batch_tokens,
                            max_sample_seqs,
                            max_seq_len,
                            &stream,
                        )?;
                        stream
                            .synchronize()
                            .map_err(|e| format!("gpu {} sync after load: {e}", placement.device_id))?;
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
        let mut proj_ptrs: Vec<[u64; 2]> = Vec::with_capacity(placements.len());
        let mut pair_sum_ptrs: Vec<[u64; 2]> = Vec::with_capacity(placements.len());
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
            proj_ptrs.push([
                sc.proj_out_bufs[0].cu_deviceptr(),
                sc.proj_out_bufs[1].cu_deviceptr(),
            ]);
            pair_sum_ptrs.push(if let Some(ref ps) = sc.pair_sum_bufs {
                [ps[0].cu_deviceptr(), ps[1].cu_deviceptr()]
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
        let autotuned: AutotunedAlgos = {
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
            for m in [8usize, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 256, 512] {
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
            let last_idx = (parallel.pp_size - 1) * parallel.tp_size;
            if let (Some(lm_w), Some(lm_out)) = (
                weights_vec[last_idx].lm_head.as_ref(),
                scratch_vec[last_idx].logits_buf.as_ref(),
            ) {
                let vocab_shard = weights_vec[last_idx].vocab_end - weights_vec[last_idx].vocab_start;
                let tuner_lm = CublasHandle::new(&contexts[last_idx], AutotunedAlgos::new())
                    .map_err(|e| format!("autotune lm cublas init: {e}"))?;
                let mut lm_jobs = Vec::new();
                for m in [8usize, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 256, 512] {
                    if m <= max_sample_seqs {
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
                let lm_algos = unsafe { tuner_lm.autotune_bf16_shapes(&streams[last_idx], &lm_jobs) }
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

        for pp_rank in 0..parallel.pp_size.saturating_sub(1) {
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

        // 6. Spawn 1 OS thread per GPU worker.
        let mut handles = Vec::with_capacity(placements.len());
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
            let next_peer = if !placement.is_last_stage {
                let dst_idx = (placement.pp_rank + 1) * parallel.tp_size + placement.tp_rank;
                Some(NextStagePeer {
                    ctx: Arc::clone(&contexts[dst_idx]),
                    hidden_slot_ptrs: hidden_ptrs[dst_idx].clone(),
                    handoff_tx: handoff_txs[idx].take().unwrap(),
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
                let peer_idx = placement.pp_rank * parallel.tp_size + peer_tp;
                Some(Tp2Peer {
                    proj_out_ptrs: proj_ptrs[peer_idx],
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
                    nvlink_embed_ptr: embed_ptrs[nv_idx],
                    nvlink_flag_ptr: flag_ptrs[nv_idx],
                    pcie_pair_sum_ptrs: pair_sum_ptrs[pcie_idx],
                    pcie_flag_ptr: flag_ptrs[pcie_idx] + 8,
                })
            } else {
                None
            };

            let worker = GpuWorker::new(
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
                next_peer,
                coord_tx,
                autotuned.clone(),
            )?;

            let handle = thread::Builder::new()
                .name(format!("gpu-worker-{}", placement.device_id))
                .spawn(move || worker.run_loop(cmd_rx, handoff_rx))
                .map_err(|e| format!("failed to spawn worker thread: {e}"))?;
            handles.push(handle);
        }

        eprintln!(
            "[chug] loaded {} ({}, {} layers, p2p_pairs={}) in {:.2}s",
            cfg.model_type,
            parallel,
            cfg.num_hidden_layers,
            p2p_pairs,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            cfg,
            parallel,
            max_seqs,
            max_seq_len,
            max_batch_tokens,
            stage0_txs,
            coord_rx,
            handles,
            next_step_id: 0,
        })
    }

    fn dispatch_stage0(&self, meta: MicrobatchMeta) -> Result<(), String> {
        for tx in &self.stage0_txs {
            tx.send(WorkerCommand::RunMicrobatch(meta.clone()))
                .map_err(|_| "stage 0 worker channel closed".to_string())?;
        }
        Ok(())
    }

    /// Runs a burst of `prompts`, generating `max_new_tokens` per prompt (greedy).
    ///
    /// With `pp_size > 1` and `prompts.len() >= 2`, splits the burst into 2
    /// microbatches that ping-pong across Stage 0 and Stage 1 simultaneously.
    /// With `prompts.len() == 1` and long prompts, pipelines prefill chunks across stages.
    pub fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<BatchGenerationResult, String> {
        let n_reqs = prompts.len();
        if n_reqs == 0 {
            return Err("prompts must not be empty".into());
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
            if p.len() + max_new_tokens > self.max_seq_len {
                return Err(format!(
                    "prompt {i} len={} + max_new_tokens={max_new_tokens} exceeds max_seq_len={}",
                    p.len(),
                    self.max_seq_len
                ));
            }
        }

        let t_start = Instant::now();
        let mut output_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); n_reqs];
        let mut first_token_at: Vec<Option<Instant>> = vec![None; n_reqs];
        let mut finished_at: Vec<Option<Instant>> = vec![None; n_reqs];

        // Single-request pipelined prefill fast path (for long prefill on PP>1)
        if n_reqs == 1 && self.parallel.pp_size > 1 && prompts[0].len() >= 512 {
            let prompt = &prompts[0];
            let num_slots = self.parallel.pp_size;
            let target_chunk = if self.parallel.pp_size >= 4 {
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
                    sample_all_sequential: false,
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
                match self.coord_rx.recv().map_err(|_| "worker closed".to_string())? {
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
            let mut cur_tok = tok0;
            let mut cur_pos = prompt.len() as u32;
            let mut is_eos = stop_on_eos && self.cfg.eos_token_ids.contains(&cur_tok);

            for _ in 1..max_new_tokens {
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
                    sample_all_sequential: true,
                })?;
                let mut gathered = Vec::with_capacity(self.parallel.tp_size);
                while gathered.len() < self.parallel.tp_size {
                    match self.coord_rx.recv().map_err(|_| "worker closed".to_string())? {
                        WorkerOutput::Error(e) => return Err(e),
                        WorkerOutput::Sampled {
                            tp_rank, vals, ids, ..
                        } => gathered.push((tp_rank, vals, ids)),
                        WorkerOutput::ChunkDone { .. } => {}
                    }
                }
                cur_tok = reduce_argmax(&gathered)[0];
                cur_pos += 1;
                output_tokens[0].push(cur_tok);
                if stop_on_eos && self.cfg.eos_token_ids.contains(&cur_tok) {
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
        let num_mb = self.parallel.pp_size.min(n_reqs).max(1);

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
        let mut ranges = Vec::with_capacity(num_mb);
        let base_n = n_reqs / num_mb;
        let rem_n = n_reqs % num_mb;
        let mut cur_r = 0usize;
        for s in 0..num_mb {
            let len = base_n + usize::from(s < rem_n);
            ranges.push(cur_r..(cur_r + len));
            cur_r += len;
        }

        for (slot, range) in ranges.into_iter().enumerate() {
            let req_ids: Vec<usize> = range.collect();
            let mut prefill_chunks = VecDeque::new();
            let mut cur_token_ids = Vec::new();
            let mut cur_positions = Vec::new();
            let mut cur_seq_ids = Vec::new();
            let mut cur_sample_indices = Vec::new();
            let mut cur_sample_reqs = Vec::new();

            // Pack prompts into prefill chunks of at most `prefill_chunk_cap` tokens so PP2
            // overlaps stage 0 and stage 1 across more micro-chunks during batched prefill.
            let prefill_chunk_cap = if self.parallel.pp_size > 1 && n_reqs >= 16 {
                self.max_batch_tokens.min(1024)
            } else {
                self.max_batch_tokens
            };
            let mut all_sample_reqs = Vec::new();
            for &rid in &req_ids {
                let p = &prompts[rid];
                if !cur_token_ids.is_empty() && cur_token_ids.len() + p.len() > prefill_chunk_cap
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
                        sample_all_sequential: false,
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
                        cur_seq_ids.push(rid as u32);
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
                            sample_all_sequential: false,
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
                    sample_all_sequential: false,
                });
                all_sample_reqs.push(cur_sample_reqs);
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

        loop {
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
                if mb.in_decode && !mb.done && !slot_in_use[mb.slot] {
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
                        seq_ids: mb.active_reqs.iter().map(|&r| r as u32).collect(),
                        sample_indices: (0..n as u32).collect(),
                        sample_all_sequential: true,
                    };
                    self.dispatch_stage0(meta)?;
                    slot_in_use[mb.slot] = true;
                }
            }

            if mbs.iter().all(|mb| mb.done) && slot_in_use.iter().all(|&u| !u) {
                break;
            }

            // Wait for the next completion message from the last stage.
            match self.coord_rx.recv().map_err(|_| "worker closed".to_string())? {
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
                                let is_eos =
                                    stop_on_eos && self.cfg.eos_token_ids.contains(&tok);
                                if max_new_tokens == 1 || is_eos {
                                    finished_at[rid] = Some(now);
                                } else {
                                    mb.active_reqs.push(rid);
                                    mb.cur_tokens.push(tok);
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
                            for ((&rid, &pos), &tok) in mb
                                .active_reqs
                                .iter()
                                .zip(&mb.cur_positions)
                                .zip(&next_toks)
                            {
                                output_tokens[rid].push(tok);
                                let is_eos =
                                    stop_on_eos && self.cfg.eos_token_ids.contains(&tok);
                                if mb.decode_steps_left == 0 || is_eos {
                                    finished_at[rid] = Some(now);
                                } else {
                                    next_active.push(rid);
                                    next_cur_tokens.push(tok);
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
