//! Generic HuggingFace `config.json` parser for dense decoder-only transformers
//! (Qwen3, Qwen2, Llama, Mistral, etc.).

use std::fs;
use std::path::Path;

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

#[derive(Clone, Debug, Deserialize)]
struct RawModelConfig {
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    vocab_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    bos_token_id: Option<u32>,
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_rope_theta() -> f32 {
    10000.0
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub eos_token_ids: Vec<u32>,
    pub bos_token_id: Option<u32>,
}

impl ModelConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("config.json");
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let raw: RawModelConfig = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;

        let num_key_value_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        let eos_token_ids = match raw.eos_token_id {
            Some(EosTokenId::Single(id)) => vec![id],
            Some(EosTokenId::Multiple(ids)) => ids,
            None => Vec::new(),
        };

        Ok(Self {
            model_type: raw.model_type,
            architectures: raw.architectures,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            tie_word_embeddings: raw.tie_word_embeddings,
            max_position_embeddings: raw.max_position_embeddings.unwrap_or(32768),
            eos_token_ids,
            bos_token_id: raw.bos_token_id,
        })
    }

    /// Computes `[vocab_start, vocab_end)` for a given TP rank.
    pub fn vocab_shard_range(&self, tp_rank: usize, tp_size: usize) -> (usize, usize) {
        let base = self.vocab_size / tp_size;
        let rem = self.vocab_size % tp_size;
        let start = tp_rank * base + tp_rank.min(rem);
        let count = base + usize::from(tp_rank < rem);
        (start, start + count)
    }

    pub fn validate_tp(&self, tp_size: usize) -> Result<(), String> {
        if !self.num_attention_heads.is_multiple_of(tp_size) {
            return Err(format!(
                "num_attention_heads={} is not divisible by tp_size={tp_size}",
                self.num_attention_heads
            ));
        }
        if !self.num_key_value_heads.is_multiple_of(tp_size) {
            return Err(format!(
                "num_key_value_heads={} is not divisible by tp_size={tp_size}",
                self.num_key_value_heads
            ));
        }
        if !self.intermediate_size.is_multiple_of(tp_size) {
            return Err(format!(
                "intermediate_size={} is not divisible by tp_size={tp_size}",
                self.intermediate_size
            ));
        }
        Ok(())
    }
}
