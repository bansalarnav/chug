//! Per-stage TP-sharded GPU weights for dense Llama/Qwen2/Qwen3-family transformers.
//!
//! Fuses Q/K/V into a single column-parallel `qkv_weight` and Gate/Up into a single
//! column-parallel `gate_up_weight` at load time, turning 7 GEMMs/layer into 4.

use std::sync::Arc;

use cuda_core::{CudaStream, DeviceBuffer};

use crate::distributed::topology::WorkerPlacement;
use crate::dtype::Bf16;
use crate::model::config::ModelConfig;
use crate::model::safetensors::SafetensorsStore;

pub struct LayerWeights {
    pub input_layernorm: DeviceBuffer<Bf16>,
    /// Fused `[ (n_q_local + 2 * n_kv_local) * head_dim, hidden_size ]`
    pub qkv_weight: DeviceBuffer<Bf16>,
    /// Optional per-head QK-norm weights (`[head_dim]`), e.g. Qwen3.
    pub q_norm: DeviceBuffer<Bf16>,
    pub k_norm: DeviceBuffer<Bf16>,
    pub has_qk_norm: bool,
    /// Row-parallel `[ hidden_size, n_q_local * head_dim ]`
    pub o_proj: DeviceBuffer<Bf16>,
    pub post_attention_layernorm: DeviceBuffer<Bf16>,
    /// Fused `[ 2 * intermediate_local, hidden_size ]`
    pub gate_up_weight: DeviceBuffer<Bf16>,
    /// Row-parallel `[ hidden_size, intermediate_local ]`
    pub down_proj: DeviceBuffer<Bf16>,
}

pub struct StageWeights {
    /// Vocab-sharded embedding table on stage 0 (`[vocab_shard, hidden_size]`).
    pub embed_tokens: Option<DeviceBuffer<Bf16>>,
    /// A shared unsharded lookup table when input embeddings reside on CPU.
    pub(crate) host_embed: Option<Arc<Vec<Bf16>>>,
    pub vocab_start: usize,
    pub vocab_end: usize,
    pub layers: Vec<LayerWeights>,
    /// Final RMSNorm on last stage (`[hidden_size]`).
    pub final_norm: Option<DeviceBuffer<Bf16>>,
    /// Vocab-sharded LM head on last stage (`[vocab_shard, hidden_size]`).
    pub lm_head: Option<DeviceBuffer<Bf16>>,
    /// Optional second shard. Stored on the preceding PP stage and held
    /// alive by both the model and the last stage's auxiliary stream.
    pub(crate) helper_lm: Option<Arc<DeviceBuffer<Bf16>>>,
    pub total_bytes: usize,
}

impl StageWeights {
    pub fn load(
        store: &SafetensorsStore,
        cfg: &ModelConfig,
        placement: &WorkerPlacement,
        stream: &Arc<CudaStream>,
    ) -> Result<Self, String> {
        Self::load_with_embedding(store, cfg, placement, stream, None, true, false)
    }

    pub(crate) fn load_with_embedding(
        store: &SafetensorsStore,
        cfg: &ModelConfig,
        placement: &WorkerPlacement,
        stream: &Arc<CudaStream>,
        host_embed: Option<Arc<Vec<Bf16>>>,
        device_embed: bool,
        sharded_head: bool,
    ) -> Result<Self, String> {
        cfg.validate_tp(placement.tp_size)?;
        let (vocab_start, vocab_end) =
            cfg.vocab_shard_range(placement.tp_rank, placement.tp_size);

        let n_q_local = cfg.num_attention_heads / placement.tp_size;
        let n_kv_local = cfg.num_key_value_heads / placement.tp_size;
        let inter_local = cfg.intermediate_size / placement.tp_size;
        let hd = cfg.head_dim;

        let mut total_bytes = 0usize;

        let embed_tokens = if placement.is_first_stage && device_embed {
            let data =
                store.read_bf16_rows("model.embed_tokens.weight", vocab_start, vocab_end)?;
            let buf = DeviceBuffer::from_host(stream, &data)
                .map_err(|e| format!("upload embed_tokens failed: {e}"))?;
            total_bytes += buf.num_bytes();
            Some(buf)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(placement.total_local_layers());
        for &(range_start, range_end) in &placement.layer_ranges {
            for layer_idx in range_start..range_end {
            let p = format!("model.layers.{layer_idx}");

            let in_norm = store.read_bf16(&format!("{p}.input_layernorm.weight"))?;
            let post_norm = store.read_bf16(&format!("{p}.post_attention_layernorm.weight"))?;

            // Column-parallel Q, K, V slices fused into [q_local; k_local; v_local]
            let q_row_start = placement.tp_rank * n_q_local * hd;
            let q_row_end = q_row_start + n_q_local * hd;
            let kv_row_start = placement.tp_rank * n_kv_local * hd;
            let kv_row_end = kv_row_start + n_kv_local * hd;

            let q_slice = store.read_bf16_rows(
                &format!("{p}.self_attn.q_proj.weight"),
                q_row_start,
                q_row_end,
            )?;
            let k_slice = store.read_bf16_rows(
                &format!("{p}.self_attn.k_proj.weight"),
                kv_row_start,
                kv_row_end,
            )?;
            let v_slice = store.read_bf16_rows(
                &format!("{p}.self_attn.v_proj.weight"),
                kv_row_start,
                kv_row_end,
            )?;

            let mut qkv_host = Vec::with_capacity(q_slice.len() + k_slice.len() + v_slice.len());
            qkv_host.extend_from_slice(&q_slice);
            qkv_host.extend_from_slice(&k_slice);
            qkv_host.extend_from_slice(&v_slice);

            let q_norm_name = format!("{p}.self_attn.q_norm.weight");
            let k_norm_name = format!("{p}.self_attn.k_norm.weight");
            let has_qk_norm = store.contains(&q_norm_name) && store.contains(&k_norm_name);
            let (q_norm_host, k_norm_host) = if has_qk_norm {
                (store.read_bf16(&q_norm_name)?, store.read_bf16(&k_norm_name)?)
            } else {
                (vec![Bf16::from_f32(1.0); hd], vec![Bf16::from_f32(1.0); hd])
            };

            // Row-parallel O projection: slice columns [q_row_start..q_row_end]
            let o_host = store.read_bf16_cols(
                &format!("{p}.self_attn.o_proj.weight"),
                q_row_start,
                q_row_end,
            )?;

            // Column-parallel Gate & Up fused into [gate_local; up_local]
            let inter_start = placement.tp_rank * inter_local;
            let inter_end = inter_start + inter_local;
            let gate_slice = store.read_bf16_rows(
                &format!("{p}.mlp.gate_proj.weight"),
                inter_start,
                inter_end,
            )?;
            let up_slice = store.read_bf16_rows(
                &format!("{p}.mlp.up_proj.weight"),
                inter_start,
                inter_end,
            )?;
            let mut gate_up_host = Vec::with_capacity(gate_slice.len() + up_slice.len());
            gate_up_host.extend_from_slice(&gate_slice);
            gate_up_host.extend_from_slice(&up_slice);

            // Row-parallel Down projection: slice columns [inter_start..inter_end]
            let down_host = store.read_bf16_cols(
                &format!("{p}.mlp.down_proj.weight"),
                inter_start,
                inter_end,
            )?;

            let input_layernorm = DeviceBuffer::from_host(stream, &in_norm)
                .map_err(|e| format!("layer {layer_idx} input_layernorm upload: {e}"))?;
            let qkv_weight = DeviceBuffer::from_host(stream, &qkv_host)
                .map_err(|e| format!("layer {layer_idx} qkv upload: {e}"))?;
            let q_norm = DeviceBuffer::from_host(stream, &q_norm_host)
                .map_err(|e| format!("layer {layer_idx} q_norm upload: {e}"))?;
            let k_norm = DeviceBuffer::from_host(stream, &k_norm_host)
                .map_err(|e| format!("layer {layer_idx} k_norm upload: {e}"))?;
            let o_proj = DeviceBuffer::from_host(stream, &o_host)
                .map_err(|e| format!("layer {layer_idx} o_proj upload: {e}"))?;
            let post_attention_layernorm = DeviceBuffer::from_host(stream, &post_norm)
                .map_err(|e| format!("layer {layer_idx} post_norm upload: {e}"))?;
            let gate_up_weight = DeviceBuffer::from_host(stream, &gate_up_host)
                .map_err(|e| format!("layer {layer_idx} gate_up upload: {e}"))?;
            let down_proj = DeviceBuffer::from_host(stream, &down_host)
                .map_err(|e| format!("layer {layer_idx} down_proj upload: {e}"))?;

            total_bytes += input_layernorm.num_bytes()
                + qkv_weight.num_bytes()
                + q_norm.num_bytes()
                + k_norm.num_bytes()
                + o_proj.num_bytes()
                + post_attention_layernorm.num_bytes()
                + gate_up_weight.num_bytes()
                + down_proj.num_bytes();

            layers.push(LayerWeights {
                input_layernorm,
                qkv_weight,
                q_norm,
                k_norm,
                has_qk_norm,
                o_proj,
                post_attention_layernorm,
                gate_up_weight,
                down_proj,
            });
            }
        }

        let load_head = |start, end| -> Result<DeviceBuffer<Bf16>, String> {
            let lm_name = if store.contains("lm_head.weight") {
                "lm_head.weight"
            } else if cfg.tie_word_embeddings {
                "model.embed_tokens.weight"
            } else {
                return Err("checkpoint has no lm_head.weight and tie_word_embeddings=false".into());
            };
            let lm_host = store.read_bf16_rows(lm_name, start, end)?;
            if lm_host.len() != (end-start)*cfg.hidden_size {
                return Err("output weight shape disagrees with model config".into());
            }
            DeviceBuffer::from_host(stream, &lm_host)
                .map_err(|e| format!("upload lm_head: {e}"))
        };
        let split = vocab_end - (vocab_end - vocab_start)/2;
        let helper_lm = if sharded_head && placement.pp_rank+2==placement.pp_size {
            let part = load_head(split, vocab_end)?;
            total_bytes += part.num_bytes();
            Some(Arc::new(part))
        } else {
            None
        };
        let (final_norm, lm_head) = if placement.is_last_stage {
            let norm_host = store.read_bf16("model.norm.weight")?;
            let fn_buf = DeviceBuffer::from_host(stream, &norm_host)
                .map_err(|e| format!("upload final_norm: {e}"))?;
            let lm_buf = load_head(vocab_start, if sharded_head { split } else { vocab_end })?;
            total_bytes += fn_buf.num_bytes() + lm_buf.num_bytes();
            (Some(fn_buf), Some(lm_buf))
        } else {
            (None, None)
        };

        Ok(Self {
            embed_tokens,
            host_embed,
            vocab_start,
            vocab_end,
            layers,
            final_norm,
            lm_head,
            helper_lm,
            total_bytes,
        })
    }
}
