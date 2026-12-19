//! Calibrate complete TP2 steps, including the rank fence and RMSNorm.
//! Call once before serving. Captured graphs remain keyed by resolved mode.
use super::*;

#[derive(Debug)]
pub struct Trial {
    pub rows: usize,
    pub decode: bool,
    pub mode: &'static str,
    pub ms: f64,
    pub selected: bool,
}

impl PipelineEngine {
    /// Supply equal-sized prompts filling one prefill step per active slot,
    /// and the microbatch row counts to exercise during decode.
    pub fn tune_cutlass(
        &mut self,
        prefill: &[Vec<u32>],
        decode_rows: &[usize],
    ) -> Result<Vec<Trial>, String> {
        let original = self.boundary;
        let result = self.calibrate(prefill, decode_rows);
        self.boundary = if result.is_ok() {
            Boundary::CutAuto
        } else {
            original
        };
        result
    }
    fn calibrate(
        &mut self,
        prefill: &[Vec<u32>],
        decode_rows: &[usize],
    ) -> Result<Vec<Trial>, String> {
        let slots = self.active_slots;
        if prefill.is_empty()
            || prefill.len() % slots != 0
            || prefill.iter().any(|p| {
                p.len() != prefill[0].len()
                    || p.is_empty()
                    || p.iter().any(|&t| t as usize >= self.cfg.vocab_size)
            })
        {
            return Err("expected equal prompts distributed evenly across slots".into());
        }
        let chunk = prefill[0].len() * (prefill.len() / slots);
        if chunk > self.max_batch_tokens
            || (slots > 1 && prefill.len() >= 16 && chunk > 1024)
            || decode_rows
                .iter()
                .any(|&m| m == 0 || m > self.max_seqs / slots || m > self.max_batch_tokens)
        {
            return Err("invalid calibration sizes".into());
        }
        let mut plans = self.cut_plans.clone();
        let mut trials = Vec::new();
        for (rows, decode) in
            std::iter::once((chunk, false)).chain(decode_rows.iter().map(|&m| (m, true)))
        {
            let lib = crate::kernels::cuda_ffi::Cutlass::load()?;
            for k in [
                self.cfg.intermediate_size / 2,
                self.cfg.num_attention_heads * self.cfg.head_dim / 2,
            ] {
                if lib.plan(rows, self.cfg.hidden_size, k).is_none() {
                    return Err(format!(
                        "missing calibration plan for {rows}x{}x{k}",
                        self.cfg.hidden_size
                    ));
                }
            }
            let probes;
            let input = if decode {
                probes = vec![vec![prefill[0][0]]; rows * slots];
                probes.as_slice()
            } else {
                prefill
            };
            let modes = ["dma", "cut-local", "cut-peer"];
            let mut times = [[0f64; 3]; 3];
            for mode in modes {
                self.set_boundary(mode)?;
                self.generate_batch(input, if decode { 4 } else { 1 }, false)?;
            }
            for rep in 0..3 {
                for j in 0..3 {
                    let i = (j + rep) % 3;
                    self.set_boundary(modes[i])?;
                    let r = self.generate_batch(input, if decode { 8 } else { 1 }, false)?;
                    times[i][rep] = if decode {
                        (r.total_elapsed_s * 1000. - r.ttft_ms.into_iter().fold(0., f64::max)) / 7.
                    } else {
                        r.total_elapsed_s * 1000.
                    };
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            // Avoid swapping a tuned vendor kernel for sub-percent noise.
            let mut best = 0;
            for i in 1..3 {
                if times[i][1] < times[0][1] * 0.99 && times[i][1] < times[best][1] {
                    best = i;
                }
            }
            self.set_boundary(modes[best])?;
            plans.insert((rows, decode), self.boundary);
            for i in 0..3 {
                trials.push(Trial {
                    rows,
                    decode,
                    mode: modes[i],
                    ms: times[i][1],
                    selected: i == best,
                });
            }
        }
        self.cut_plans = plans;
        Ok(trials)
    }
}
