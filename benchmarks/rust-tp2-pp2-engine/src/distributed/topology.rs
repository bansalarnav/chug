//! Generic Tensor Parallelism (TP) + Pipeline Parallelism (PP) topology planner.
//!
//! Maps `(tp_size, pp_size, device_ids)` and `num_layers` into per-worker stage
//! assignments without hardcoding any model or GPU layout.

use std::fmt;

#[derive(Clone, Debug)]
pub struct ParallelConfig {
    pub tp_size: usize,
    pub pp_size: usize,
    /// Ordered GPU device ordinals, grouped by PP stage then TP rank:
    /// `stage_s_devices = device_ids[s * tp_size .. (s + 1) * tp_size]`.
    /// For bly's NVLink pairs (0-1 and 2-3), `[0, 1, 2, 3]` with `tp=2, pp=2`
    /// places TP inside each NVLink pair and PP across PCIe.
    pub device_ids: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct WorkerPlacement {
    pub global_rank: usize,
    pub device_id: i32,
    pub pp_rank: usize,
    pub pp_size: usize,
    pub tp_rank: usize,
    pub tp_size: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    /// Disjoint global layer ranges assigned to this physical stage across virtual stages (`V >= 1`).
    pub layer_ranges: Vec<(usize, usize)>,
    /// Local index ranges into `weights.layers` / `kv.k` for each virtual stage `0..v_stages`.
    pub vstage_local_ranges: Vec<(usize, usize)>,
    pub is_first_stage: bool,
    pub is_last_stage: bool,
}

impl WorkerPlacement {
    pub fn v_stages(&self) -> usize {
        self.vstage_local_ranges.len().max(1)
    }

    pub fn total_local_layers(&self) -> usize {
        self.layer_ranges.iter().map(|(s, e)| e - s).sum()
    }
}

impl ParallelConfig {
    pub fn new(tp_size: usize, pp_size: usize, device_ids: Vec<i32>) -> Result<Self, String> {
        if tp_size == 0 || pp_size == 0 {
            return Err("tp_size and pp_size must be >= 1".into());
        }
        let world_size = tp_size * pp_size;
        if device_ids.len() != world_size {
            return Err(format!(
                "device_ids.len()={} must equal tp_size*pp_size={world_size}",
                device_ids.len()
            ));
        }
        Ok(Self {
            tp_size,
            pp_size,
            device_ids,
        })
    }

    pub fn world_size(&self) -> usize {
        self.tp_size * self.pp_size
    }

    pub fn stage_devices(&self, pp_rank: usize) -> &[i32] {
        let start = pp_rank * self.tp_size;
        &self.device_ids[start..start + self.tp_size]
    }

    /// Evenly partitions `num_layers` across `pp_size` stages.
    pub fn layer_range(&self, pp_rank: usize, num_layers: usize) -> (usize, usize) {
        let base = num_layers / self.pp_size;
        let rem = num_layers % self.pp_size;
        let start = pp_rank * base + pp_rank.min(rem);
        let count = base + usize::from(pp_rank < rem);
        (start, start + count)
    }

    pub fn placements(&self, num_layers: usize) -> Vec<WorkerPlacement> {
        self.placements_interleaved(num_layers, 1)
    }

    pub fn placements_interleaved(&self, num_layers: usize, v_stages: usize) -> Vec<WorkerPlacement> {
        let v_stages = v_stages.max(1);
        let total_v = self.pp_size * v_stages;
        let base = num_layers / total_v;
        let rem = num_layers % total_v;

        let mut per_stage_ranges: Vec<Vec<(usize, usize)>> = vec![Vec::with_capacity(v_stages); self.pp_size];
        let mut offset = 0usize;
        for vs in 0..total_v {
            let count = base + usize::from(vs < rem);
            let pp_rank = vs % self.pp_size;
            per_stage_ranges[pp_rank].push((offset, offset + count));
            offset += count;
        }

        let mut out = Vec::with_capacity(self.world_size());
        for pp_rank in 0..self.pp_size {
            let layer_ranges = per_stage_ranges[pp_rank].clone();
            let mut local_off = 0usize;
            let mut vstage_local_ranges = Vec::with_capacity(layer_ranges.len());
            for &(s, e) in &layer_ranges {
                let len = e - s;
                vstage_local_ranges.push((local_off, local_off + len));
                local_off += len;
            }
            let (layer_start, layer_end) = if layer_ranges.len() == 1 {
                layer_ranges[0]
            } else {
                (0, local_off)
            };
            for tp_rank in 0..self.tp_size {
                let global_rank = pp_rank * self.tp_size + tp_rank;
                out.push(WorkerPlacement {
                    global_rank,
                    device_id: self.device_ids[global_rank],
                    pp_rank,
                    pp_size: self.pp_size,
                    tp_rank,
                    tp_size: self.tp_size,
                    layer_start,
                    layer_end,
                    layer_ranges: layer_ranges.clone(),
                    vstage_local_ranges: vstage_local_ranges.clone(),
                    is_first_stage: pp_rank == 0,
                    is_last_stage: pp_rank + 1 == self.pp_size,
                });
            }
        }
        out
    }
}

impl fmt::Display for ParallelConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TP{}+PP{} (devices={:?})",
            self.tp_size, self.pp_size, self.device_ids
        )
    }
}
