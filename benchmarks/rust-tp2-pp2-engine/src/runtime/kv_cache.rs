//! Preallocated per-stage KV cache and activation scratch buffers.
//!
//! Zero device allocations happen during prefill or decode. `hidden_slots` is
//! allocated per in-flight microbatch so pipeline stages can overlap P2P
//! writes for microbatch `k` with compute on microbatch `k-1`.

use std::sync::Arc;

use cuda_core::{CudaStream, DeviceBuffer};

use crate::distributed::topology::WorkerPlacement;
use crate::dtype::Bf16;
use crate::model::config::ModelConfig;

pub struct StageKvCache {
    /// One `[max_seqs, max_seq_len, n_kv_local, head_dim]` K buffer per local layer.
    pub k: Vec<DeviceBuffer<Bf16>>,
    /// One `[max_seqs, max_seq_len, n_kv_local, head_dim]` V buffer per local layer.
    pub v: Vec<DeviceBuffer<Bf16>>,
    pub max_seqs: usize,
    pub max_seq_len: usize,
    /// Distance in tokens between successive sequence identifiers.
    /// A unit stride means identifiers are absolute base offsets.
    pub(crate) seq_stride: usize,
    pub n_kv_local: usize,
    pub head_dim: usize,
    pub total_bytes: usize,
}

impl StageKvCache {
    pub fn new(
        cfg: &ModelConfig,
        placement: &WorkerPlacement,
        max_seqs: usize,
        max_seq_len: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self, String> {
        Self::with_budget(cfg, placement, max_seqs, max_seq_len, None, stream)
    }

    pub(crate) fn with_budget(
        cfg:&ModelConfig,
        placement:&WorkerPlacement,
        max_seqs:usize,
        max_seq_len:usize,
        tokens:Option<usize>,
        stream:&Arc<CudaStream>,
    )->Result<Self,String> {
        let num_local_layers = placement.total_local_layers();
        let n_kv_local = cfg.num_key_value_heads / placement.tp_size;
        let hd = cfg.head_dim;
        let capacity = tokens.or_else(||max_seqs.checked_mul(max_seq_len))
            .ok_or("KV token capacity overflow")?;
        let elems_per_layer = capacity.checked_mul(n_kv_local)
            .and_then(|n|n.checked_mul(hd)).ok_or("KV element count overflow")?;

        let mut k = Vec::with_capacity(num_local_layers);
        let mut v = Vec::with_capacity(num_local_layers);
        let mut total_bytes = 0usize;

        for l in 0..num_local_layers {
            let kb = DeviceBuffer::<Bf16>::zeroed(stream, elems_per_layer)
                .map_err(|e| format!("KV cache K alloc failed at local layer {l}: {e}"))?;
            let vb = DeviceBuffer::<Bf16>::zeroed(stream, elems_per_layer)
                .map_err(|e| format!("KV cache V alloc failed at local layer {l}: {e}"))?;
            total_bytes += kb.num_bytes() + vb.num_bytes();
            k.push(kb);
            v.push(vb);
        }

        Ok(Self {
            k,
            v,
            max_seqs,
            max_seq_len,
            seq_stride: if tokens.is_some() {1} else {max_seq_len},
            n_kv_local,
            head_dim: hd,
            total_bytes,
        })
    }
}

pub struct ScratchBuffers {
    /// Per-slot hidden states (`num_slots` slots of `[max_batch_tokens, hidden_size]`) for PP pipelining.
    pub hidden_slots: Vec<DeviceBuffer<Bf16>>,
    pub norm_buf: DeviceBuffer<Bf16>,
    pub qkv_buf: DeviceBuffer<Bf16>,
    pub q_buf: DeviceBuffer<Bf16>,
    pub attn_out_buf: DeviceBuffer<Bf16>,
    /// Double-buffered projection output `[max_batch_tokens, hidden_size]`
    /// (index 0 = attn o_proj, index 1 = mlp down_proj) for lockstep P2P all-reduce.
    pub proj_out_bufs: [DeviceBuffer<Bf16>; 2],
    /// Double-buffered NVLink pair-sum buffer `[max_batch_tokens, hidden_size]` for hierarchical TP4 or incoming TP2 CUTLASS tiles.
    pub pair_sum_bufs: Option<[DeviceBuffer<Bf16>; 2]>,
    /// Double-buffered PCIe DMA receive buffer `[max_batch_tokens, hidden_size]` for zero-SM overlapped TP4 DMA all-reduce.
    pub pcie_recv_bufs: Option<[DeviceBuffer<Bf16>; 2]>,
    /// Dedicated partial embedding buffer `[max_batch_tokens, hidden_size]` for P2P embed reduce.
    pub embed_buf: DeviceBuffer<Bf16>,
    /// Monotonic 4-element device flag `[nv_arr, nv_cnt, pcie_arr, pcie_cnt]` for P2P barriers.
    pub ar_flag: DeviceBuffer<u32>,
    pub gate_up_buf: DeviceBuffer<Bf16>,
    pub swiglu_buf: DeviceBuffer<Bf16>,
    /// Token IDs on device (`[max_batch_tokens]`).
    pub token_ids: DeviceBuffer<u32>,
    /// Positions on device (`[max_batch_tokens]`).
    pub positions: DeviceBuffer<u32>,
    /// Sequence slot IDs on device (`[max_batch_tokens]`).
    pub seq_ids: DeviceBuffer<u32>,
    /// Indices of tokens to sample (`[max_sample_seqs]`).
    pub sample_indices: DeviceBuffer<u32>,
    /// Gathered last-token hidden states (`[max_sample_seqs, hidden_size]`).
    pub sample_hidden: DeviceBuffer<Bf16>,
    /// Local vocab-sharded logits (`[max_sample_seqs, vocab_shard]`), allocated only on last stage.
    pub logits_buf: Option<DeviceBuffer<Bf16>>,
    pub argmax_vals: Option<DeviceBuffer<f32>>,
    pub argmax_ids: Option<DeviceBuffer<u32>>,
    pub max_batch_tokens: usize,
    pub max_sample_seqs: usize,
    pub total_bytes: usize,
}

impl ScratchBuffers {
    pub fn new(
        cfg: &ModelConfig,
        placement: &WorkerPlacement,
        max_batch_tokens: usize,
        max_sample_seqs: usize,
        num_slots: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let n_q_local = cfg.num_attention_heads / placement.tp_size;
        let n_kv_local = cfg.num_key_value_heads / placement.tp_size;
        let inter_local = cfg.intermediate_size / placement.tp_size;
        let hd = cfg.head_dim;

        let mut hidden_slots = Vec::with_capacity(num_slots);
        let mut hidden_bytes = 0usize;
        for s in 0..num_slots {
            let hb = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
                .map_err(|e| format!("scratch hidden[{s}]: {e}"))?;
            hidden_bytes += hb.num_bytes();
            hidden_slots.push(hb);
        }
        let norm_buf = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
            .map_err(|e| format!("scratch norm: {e}"))?;
        let qkv_buf = DeviceBuffer::<Bf16>::zeroed(
            stream,
            max_batch_tokens * (n_q_local + 2 * n_kv_local) * hd,
        )
        .map_err(|e| format!("scratch qkv: {e}"))?;
        let q_buf = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * n_q_local * hd)
            .map_err(|e| format!("scratch q: {e}"))?;
        let attn_out_buf = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * n_q_local * hd)
            .map_err(|e| format!("scratch attn_out: {e}"))?;
        let proj_out0 = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
            .map_err(|e| format!("scratch proj_out0: {e}"))?;
        let proj_out1 = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
            .map_err(|e| format!("scratch proj_out1: {e}"))?;
        let (pair_sum_bufs, pcie_recv_bufs, pair_sum_bytes) = if placement.tp_size == 4
            || (placement.tp_size == 2 && std::env::var_os("CHUG_CUTLASS_PLAN").is_some())
        {
            let ps0 = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
                .map_err(|e| format!("scratch pair_sum0: {e}"))?;
            let ps1 = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
                .map_err(|e| format!("scratch pair_sum1: {e}"))?;
            let (pr, pr_b) = if placement.tp_size == 4 {
                let pr0 = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
                    .map_err(|e| format!("scratch pcie_recv0: {e}"))?;
                let pr1 = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
                    .map_err(|e| format!("scratch pcie_recv1: {e}"))?;
                let pb = pr0.num_bytes() + pr1.num_bytes();
                (Some([pr0, pr1]), pb)
            } else {
                (None, 0)
            };
            let b = ps0.num_bytes() + ps1.num_bytes() + pr_b;
            (Some([ps0, ps1]), pr, b)
        } else {
            (None, None, 0)
        };
        let embed_buf = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * h)
            .map_err(|e| format!("scratch embed_buf: {e}"))?;
        let ar_flag =
            DeviceBuffer::<u32>::zeroed(stream, 4 + max_batch_tokens.div_ceil(64) * h.div_ceil(64))
                .map_err(|e| format!("scratch ar_flag: {e}"))?;
        let gate_up_buf = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * 2 * inter_local)
            .map_err(|e| format!("scratch gate_up: {e}"))?;
        let swiglu_buf = DeviceBuffer::<Bf16>::zeroed(stream, max_batch_tokens * inter_local)
            .map_err(|e| format!("scratch swiglu: {e}"))?;

        let token_ids = DeviceBuffer::<u32>::zeroed(stream, max_batch_tokens)
            .map_err(|e| format!("scratch token_ids: {e}"))?;
        let positions = DeviceBuffer::<u32>::zeroed(stream, max_batch_tokens)
            .map_err(|e| format!("scratch positions: {e}"))?;
        let seq_ids = DeviceBuffer::<u32>::zeroed(stream, max_batch_tokens)
            .map_err(|e| format!("scratch seq_ids: {e}"))?;
        let sample_indices = DeviceBuffer::<u32>::zeroed(stream, max_sample_seqs)
            .map_err(|e| format!("scratch sample_indices: {e}"))?;
        let sample_hidden = DeviceBuffer::<Bf16>::zeroed(stream, max_sample_seqs * h)
            .map_err(|e| format!("scratch sample_hidden: {e}"))?;

        let mut total_bytes = hidden_bytes
            + norm_buf.num_bytes()
            + qkv_buf.num_bytes()
            + q_buf.num_bytes()
            + attn_out_buf.num_bytes()
            + proj_out0.num_bytes()
            + proj_out1.num_bytes()
            + pair_sum_bytes
            + embed_buf.num_bytes()
            + ar_flag.num_bytes()
            + gate_up_buf.num_bytes()
            + swiglu_buf.num_bytes()
            + token_ids.num_bytes()
            + positions.num_bytes()
            + seq_ids.num_bytes()
            + sample_indices.num_bytes()
            + sample_hidden.num_bytes();

        let (logits_buf, argmax_vals, argmax_ids) = if placement.is_last_stage {
            let (vs, ve) = cfg.vocab_shard_range(placement.tp_rank, placement.tp_size);
            let vocab_shard = ve - vs;
            let lb = DeviceBuffer::<Bf16>::zeroed(stream, max_sample_seqs * vocab_shard)
                .map_err(|e| format!("scratch logits: {e}"))?;
            let av = DeviceBuffer::<f32>::zeroed(stream, max_sample_seqs)
                .map_err(|e| format!("scratch argmax_vals: {e}"))?;
            let ai = DeviceBuffer::<u32>::zeroed(stream, max_sample_seqs)
                .map_err(|e| format!("scratch argmax_ids: {e}"))?;
            total_bytes += lb.num_bytes() + av.num_bytes() + ai.num_bytes();
            (Some(lb), Some(av), Some(ai))
        } else {
            (None, None, None)
        };

        Ok(Self {
            hidden_slots,
            norm_buf,
            qkv_buf,
            q_buf,
            attn_out_buf,
            proj_out_bufs: [proj_out0, proj_out1],
            pair_sum_bufs,
            pcie_recv_bufs,
            embed_buf,
            ar_flag,
            gate_up_buf,
            swiglu_buf,
            token_ids,
            positions,
            seq_ids,
            sample_indices,
            sample_hidden,
            logits_buf,
            argmax_vals,
            argmax_ids,
            max_batch_tokens,
            max_sample_seqs,
            total_bytes,
        })
    }
}
