//! Estimate when overlapping two sets of decode rows repays a second
//! read of the weights. This is a calibrated heuristic, not a guarantee.
//! Global rates come from independent hardware probes, never a model run.
use super::{KernelPlan, ModelConfig};

#[derive(Clone, Copy)]
struct Rates {
    memory: f64,  // local bytes/s, per GPU
    compute: f64, // dense BF16 FLOPs/s, per GPU
    cut: f64,     // aggregate bytes/s in one direction between the two pairs
}

impl Rates {
    fn parse(value: &str) -> Result<Self, String> {
        let err = "CHUG_TP4_RATES expects positive local GB/s,dense TFLOP/s,cross-pair GB/s";
        let mut fields = value.split(',');
        let mut next = |scale: f64| {
            fields
                .next()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .map(|x| x * scale)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or(err)
        };
        let rates = Self {
            memory: next(1e9)?,
            compute: next(1e12)?,
            cut: next(1e9)?,
        };
        if fields.next().is_some() {
            return Err(err.into());
        }
        Ok(rates)
    }

    /// A conventional pass costs max(W, F*m) + L*m. Here W is the
    /// weight streaming time, F and L the compute and wire time per row.
    /// In the optimistic two-way schedule both reads can overlap exchange,
    /// giving max(2W, F*m, L*m). Their intersection has two branches,
    /// depending on whether a single GEMM is bandwidth or compute bound.
    fn crossover(self, weights_per_rank: f64, hidden: usize) -> usize {
        let w = 2.0 * weights_per_rank / self.memory;
        let f = 2.0 * weights_per_rank / self.compute;
        // Both output matrices per layer cross the slow cut exactly once.
        let l = 4.0 * hidden as f64 / self.cut;
        let rows = (w / l).min(2.0 * w / (f + l));
        // An exact tie favors reading the weights only once.
        (rows.floor() as usize).saturating_add(1).max(64)
    }
}

impl KernelPlan {
    pub(crate) fn for_model(value: &str, cfg: &ModelConfig) -> Result<Self, String> {
        if !value.split('+').any(|v| v == "dual=auto") {
            return Self::parse(value);
        }
        let rates = Rates::parse(
            &std::env::var("CHUG_TP4_RATES")
                .map_err(|_| "dual=auto requires CHUG_TP4_RATES from the hardware probes")?,
        )?;
        let head_width = cfg.head_dim as f64;
        let qkv = (cfg.num_attention_heads as f64 + cfg.num_key_value_heads as f64) * head_width;
        let layer = cfg.hidden_size as f64 * (2.0 * qkv + 3.0 * cfg.intermediate_size as f64);
        let threshold = rates.crossover(layer / 4.0, cfg.hidden_size);
        let option = format!("dual={threshold}");
        let resolved = value
            .split('+')
            .map(|v| if v == "dual=auto" { option.as_str() } else { v })
            .collect::<Vec<_>>()
            .join("+");
        Self::parse(&resolved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_requires_three_finite_rates() {
        for s in [
            "", "1,2", "3,4,5,6", "0,1,2", "-1,1,2", "1,NaN,3", "2,3,inf",
        ] {
            assert!(Rates::parse(s).is_err());
        }
        let r = Rates::parse("500, 100, 20").unwrap();
        assert_eq!((r.memory, r.compute, r.cut), (5.0e11, 1.0e14, 2.0e10));
    }

    #[test]
    fn crossover_matches_cost_for_different_balance_points() {
        for link in [3.0, 9.0, 20.0, 100.0] {
            let rates = Rates::parse(&format!("500,100,{link}")).unwrap();
            let weights = 96e6;
            let hidden = 4096;
            let rows = rates.crossover(weights, hidden);
            let estimate = |rows: usize| {
                let reads = 2.0 * weights / rates.memory;
                let math = rows as f64 * 2.0 * weights / rates.compute;
                let wire = rows as f64 * 4.0 * hidden as f64 / rates.cut;
                (reads.max(math) + wire, (2.0 * reads).max(math).max(wire))
            };
            let (one, two) = estimate(rows);
            assert!(one > two);
            let (one, two) = estimate(rows - 1);
            assert!(rows == 64 || one <= two);
        }
    }
}
