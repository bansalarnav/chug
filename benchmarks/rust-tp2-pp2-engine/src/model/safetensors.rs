//! Zero-copy memory-mapped `.safetensors` reader supporting both single-file
//! and sharded HuggingFace checkpoints (`model.safetensors.index.json`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;

use crate::dtype::{Bf16, F16};

#[derive(Clone, Debug, Deserialize)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

#[derive(Clone, Debug, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub file_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct SafetensorsStore {
    mmaps: Vec<Mmap>,
    tensors: HashMap<String, TensorInfo>,
}

impl SafetensorsStore {
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index_path.exists() {
            let text = fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
            let index: IndexFile = serde_json::from_str(&text)
                .map_err(|e| format!("failed to parse {}: {e}", index_path.display()))?;
            let mut unique: Vec<String> = index.weight_map.into_values().collect();
            unique.sort();
            unique.dedup();
            unique.into_iter().map(|f| model_dir.join(f)).collect()
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.exists() {
                return Err(format!(
                    "neither model.safetensors.index.json nor model.safetensors found in {}",
                    model_dir.display()
                ));
            }
            vec![single]
        };

        let mut mmaps = Vec::with_capacity(files.len());
        let mut tensors = HashMap::new();

        for (file_idx, path) in files.iter().enumerate() {
            let file =
                File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            // SAFETY: Checkpoint files are read-only while mapped.
            let mmap = unsafe {
                Mmap::map(&file).map_err(|e| format!("failed to mmap {}: {e}", path.display()))?
            };
            if mmap.len() < 8 {
                return Err(format!("safetensors file too small: {}", path.display()));
            }
            let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let header_end = 8 + header_len;
            if header_end > mmap.len() {
                return Err(format!(
                    "safetensors header overflows file: {}",
                    path.display()
                ));
            }
            let header_val: serde_json::Value = serde_json::from_slice(&mmap[8..header_end])
                .map_err(|e| format!("failed to parse header in {}: {e}", path.display()))?;
            let obj = header_val
                .as_object()
                .ok_or_else(|| format!("invalid safetensors header in {}", path.display()))?;

            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let entry: TensorHeaderEntry = serde_json::from_value(val.clone())
                    .map_err(|e| format!("bad tensor entry '{name}' in {}: {e}", path.display()))?;
                let data_start = header_end + entry.data_offsets[0];
                let data_end = header_end + entry.data_offsets[1];
                if data_end > mmap.len() || data_start > data_end {
                    return Err(format!(
                        "tensor '{name}' offsets out of bounds in {}",
                        path.display()
                    ));
                }
                tensors.insert(
                    name.clone(),
                    TensorInfo {
                        file_idx,
                        dtype: entry.dtype,
                        shape: entry.shape,
                        data_start,
                        data_end,
                    },
                );
            }
            mmaps.push(mmap);
        }

        Ok(Self { mmaps, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in checkpoint"))
    }

    fn raw_bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.mmaps[info.file_idx][info.data_start..info.data_end]
    }

    /// Reads an entire 1D or 2D tensor as `Vec<Bf16>`.
    pub fn read_bf16(&self, name: &str) -> Result<Vec<Bf16>, String> {
        let info = self.info(name)?;
        let bytes = self.raw_bytes(info);
        bytes_to_bf16(bytes, &info.dtype, name)
    }

    /// Reads a row slice `[row_start..row_end, :]` of a 2D tensor `[rows, cols]` as `Vec<Bf16>`.
    pub fn read_bf16_rows(
        &self,
        name: &str,
        row_start: usize,
        row_end: usize,
    ) -> Result<Vec<Bf16>, String> {
        let info = self.info(name)?;
        if info.shape.len() != 2 {
            return Err(format!(
                "expected 2D tensor for '{name}', got shape {:?}",
                info.shape
            ));
        }
        let rows = info.shape[0];
        let cols = info.shape[1];
        if row_start > row_end || row_end > rows {
            return Err(format!(
                "row slice {row_start}..{row_end} out of bounds for '{name}' ({rows}x{cols})"
            ));
        }
        let elem_bytes = dtype_size(&info.dtype)?;
        let bytes = self.raw_bytes(info);
        let byte_start = row_start * cols * elem_bytes;
        let byte_end = row_end * cols * elem_bytes;
        bytes_to_bf16(&bytes[byte_start..byte_end], &info.dtype, name)
    }

    /// Reads a column slice `[:, col_start..col_end]` of a 2D tensor `[rows, cols]` as `Vec<Bf16>`.
    pub fn read_bf16_cols(
        &self,
        name: &str,
        col_start: usize,
        col_end: usize,
    ) -> Result<Vec<Bf16>, String> {
        let info = self.info(name)?;
        if info.shape.len() != 2 {
            return Err(format!(
                "expected 2D tensor for '{name}', got shape {:?}",
                info.shape
            ));
        }
        let rows = info.shape[0];
        let cols = info.shape[1];
        if col_start > col_end || col_end > cols {
            return Err(format!(
                "col slice {col_start}..{col_end} out of bounds for '{name}' ({rows}x{cols})"
            ));
        }
        let sub_cols = col_end - col_start;
        let _elem_bytes = dtype_size(&info.dtype)?;
        let bytes = self.raw_bytes(info);
        let mut out = Vec::with_capacity(rows * sub_cols);

        match info.dtype.as_str() {
            "BF16" => {
                for r in 0..rows {
                    let row_off = (r * cols + col_start) * 2;
                    let row_bytes = &bytes[row_off..row_off + sub_cols * 2];
                    for chunk in row_bytes.chunks_exact(2) {
                        out.push(Bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])));
                    }
                }
            }
            "F16" => {
                for r in 0..rows {
                    let row_off = (r * cols + col_start) * 2;
                    let row_bytes = &bytes[row_off..row_off + sub_cols * 2];
                    for chunk in row_bytes.chunks_exact(2) {
                        let v = F16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                        out.push(Bf16::from_f32(v));
                    }
                }
            }
            "F32" => {
                for r in 0..rows {
                    let row_off = (r * cols + col_start) * 4;
                    let row_bytes = &bytes[row_off..row_off + sub_cols * 4];
                    for chunk in row_bytes.chunks_exact(4) {
                        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        out.push(Bf16::from_f32(v));
                    }
                }
            }
            other => {
                return Err(format!("unsupported dtype '{other}' for tensor '{name}'"));
            }
        }
        Ok(out)
    }
}

fn dtype_size(dtype: &str) -> Result<usize, String> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        other => Err(format!("unsupported safetensors dtype '{other}'")),
    }
}

fn bytes_to_bf16(bytes: &[u8], dtype: &str, name: &str) -> Result<Vec<Bf16>, String> {
    match dtype {
        "BF16" => {
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(2) {
                out.push(Bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        "F16" => {
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(2) {
                let v = F16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                out.push(Bf16::from_f32(v));
            }
            Ok(out)
        }
        "F32" => {
            let n = bytes.len() / 4;
            let mut out = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(Bf16::from_f32(v));
            }
            Ok(out)
        }
        other => Err(format!("unsupported dtype '{other}' for tensor '{name}'")),
    }
}
