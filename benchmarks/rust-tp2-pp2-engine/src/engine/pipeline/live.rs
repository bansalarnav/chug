//! Iteration-level scheduling over a bounded set of physical KV rows.
use super::*;
use std::sync::mpsc::TryRecvError;

pub struct Request {
    pub prompt: Vec<u32>,
    pub limit: usize,
    pub stop_on_eos: bool,
    pub reply: Sender<Result<Token, String>>,
}
pub struct Token {
    pub id: u32,
    pub last: bool,
    pub at: Instant,
}
#[derive(Default, Debug)]
pub struct Stats {
    pub admitted: usize,
    pub max_active: usize,
    pub peak_reserved_tokens: usize,
    pub deferred_admissions: usize,
    pub replacements: usize,
    pub prefill_steps: usize,
    pub decode_steps: usize,
    /// Included in both prefill_steps and decode_steps.
    pub mixed_steps: usize,
    pub decode_rows: usize,
    pub max_rows: usize,
    pub min_busy_cap: Option<usize>,
    pub max_busy_cap: Option<usize>,
}
struct Row {
    admission: usize,
    kv: u32,
    request: Request,
    pos: usize,
    generated: usize,
    token: u32,
}
#[derive(Default)]
struct Flight {
    observe: Option<(Instant, usize)>,
    step: usize,
    rows: Vec<usize>,
    sampled: Vec<usize>,
    ranks: Vec<usize>,
    shards: Vec<(usize, Vec<f32>, Vec<u32>)>,
}

// Reserve one row for each ready decoder and give the remaining token
// budget to the prompt queue. If the cap is too small to serve both,
// alternate queues so neither can starve. Divide requests among idle PP slots.
fn step_size(
    prompts: usize,
    decoders: usize,
    idle: usize,
    cap: usize,
    mix: bool,
    prefer_decode: bool,
) -> (usize, usize) {
    let p = prompts.div_ceil(idle);
    let d = decoders.div_ceil(idle);
    if mix && p > 0 && d > 0 && cap > 1 {
        (d.min(cap - 1), p)
    } else if d > 0 && (p == 0 || prefer_decode) {
        (d, 0)
    } else {
        (0, p)
    }
}

/// Estimate the prompt budget from end-to-end traversal time. Measure
/// whole steps including transfers and queueing, with a bit of headroom
/// for the next handoff. Never resize or recapture a pure decode graph.
struct PromptBudget {
    max: usize,
    target_ms: Option<usize>,
    current: usize,
}

impl PromptBudget {
    fn new(max: usize, target_ms: Option<usize>) -> Self {
        Self {
            max,
            target_ms,
            current: max,
        }
    }

    fn observe(&mut self, rows: usize, elapsed: std::time::Duration) {
        let Some(target) = self.target_ms else { return };
        if rows == 0 || elapsed.is_zero() {
            return;
        }
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        let wanted = target as f64 * 0.90;
        // A tiny tail with a fixed launch cost should not be extrapolated
        // to a full batch. A late step still provides a useful upper bound.
        if elapsed_ms < wanted && rows * 2 < self.current {
            return;
        }
        let estimated = (rows as f64 * wanted / elapsed_ms) as usize;
        // Limit plan churn. Never override a smaller explicit cap.
        let quantum = 64.min(self.max);
        let aligned = estimated.clamp(quantum, self.max) / quantum * quantum;
        if elapsed_ms > target as f64 {
            self.current = self.current.min(aligned);
        } else if rows >= self.current * 3 / 4 && elapsed_ms < wanted * 0.9 {
            self.current = self
                .current
                .max(aligned.min(self.current.saturating_mul(2)));
        } else if elapsed_ms >= wanted && rows >= self.current * 3 / 4 {
            self.current = self.current.min(aligned);
        }
    }

    fn limit(&self, ready: usize) -> usize {
        // Reserve one prompt row without dropping ready decoders where
        // the configured cap permits. A time target remains best effort.
        self.current.max(ready.saturating_add(1).min(self.max))
    }
}

impl PipelineEngine {
    /// Let prompt and decode rows share one traversal of the model. This
    /// preserves greedy request semantics but may change floating point order.
    pub fn set_mix_live(&mut self, enabled: bool) {
        self.mix_live = enabled;
    }

    /// Bound the next prefill when a decode is queued, while allowing large
    /// prompt batches during fill. The limit never increases the normal cap.
    pub fn set_busy_prefill_cap(&mut self, cap: Option<usize>) -> Result<(), String> {
        if cap == Some(0) {
            return Err("busy prefill cap must be positive".into());
        }
        self.busy_prefill_cap = cap;
        Ok(())
    }

    /// Set a soft target for mixed step latency, in milliseconds. The
    /// original cap remains the hard upper bound. None disables feedback.
    pub fn set_live_target_ms(&mut self, target: Option<usize>) -> Result<(), String> {
        if target == Some(0) {
            return Err("target must be positive".into());
        }
        self.live_target_ms = target;
        Ok(())
    }

    /// Serve until all producers disconnect and the outstanding requests drain.
    /// Each request owns a KV row through its final rank acknowledgement.
    /// With refill=false, wait for the current cohort before admitting more.
    pub fn serve(
        &mut self,
        input: Receiver<Request>,
        capacity: usize,
        refill: bool,
    ) -> Result<Stats, String> {
        self.serve_with_pool(input, capacity, refill, capacity)
    }

    /// Keep the admission limit fixed while rotating through a larger physical
    /// row pool. Useful for checking reuse against a fresh row per request.
    pub fn serve_with_pool(
        &mut self,
        input: Receiver<Request>,
        capacity: usize,
        refill: bool,
        pool: usize,
    ) -> Result<Stats, String> {
        self.serve_inner(input, capacity, refill, pool, None)
    }

    /// Evaluation only. Emit the actual greedy predictions, but feed
    /// back the supplied token ids, in admission order, on every step.
    /// A disconnected receiver still causes the request to finish early.
    pub fn score_live_prefixes(
        &mut self,
        input: Receiver<Request>,
        capacity: usize,
        reference: &[Vec<u32>],
    ) -> Result<Stats, String> {
        self.serve_inner(input, capacity, true, capacity, Some(reference))
    }

    fn serve_inner(
        &mut self,
        input: Receiver<Request>,
        capacity: usize,
        refill: bool,
        pool: usize,
        reference: Option<&[Vec<u32>]>,
    ) -> Result<Stats, String> {
        if capacity == 0 || capacity > pool || pool > self.max_seqs {
            return Err("invalid live capacity".into());
        }
        let idle_cap = std::env::var("CHUG_LIVE_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .map_or(self.max_batch_tokens, |v| v.min(self.max_batch_tokens));
        let busy_cap = idle_cap.min(self.busy_prefill_cap.unwrap_or(idle_cap));
        let mut budget = PromptBudget::new(busy_cap, self.live_target_ms);
        let mut stats = Stats::default();
        let mut arena = self.kv_tokens.map(arena::Arena::new);
        let mut deferred = None;
        let mut available: VecDeque<_> = (0..pool as u32).collect();
        let mut free: Vec<_> = (0..capacity).rev().collect();
        let mut rows: Vec<Option<Row>> = (0..capacity).map(|_| None).collect();
        let mut flights: Vec<Flight> = (0..self.active_slots).map(|_| Flight::default()).collect();
        let (mut prefill, mut decode) = (VecDeque::new(), VecDeque::new());
        let mut closed = false;
        let mut prefer_decode = false;
        loop {
            if refill || free.len() == capacity {
                while !closed && !free.is_empty() {
                    let next = if let Some(request) = deferred.take() {
                        Ok(request)
                    } else if free.len() == capacity {
                        input.recv().map_err(|_| TryRecvError::Disconnected)
                    } else {
                        input.try_recv()
                    };
                    let request = match next {
                        Ok(r) => r,
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            closed = true;
                            break;
                        }
                    };
                    if request.prompt.is_empty()
                        || request.limit == 0
                        || request.prompt.len().saturating_add(request.limit) > self.max_seq_len
                        || request
                            .prompt
                            .iter()
                            .any(|&t| t as usize >= self.cfg.vocab_size)
                    {
                        let _ = request
                            .reply
                            .send(Err("invalid prompt or generation limit".into()));
                        continue;
                    }
                    if let Some(forced) = reference {
                        let tokens = forced.get(stats.admitted).ok_or("missing live reference")?;
                        if request.stop_on_eos
                            || tokens.len() != request.limit
                            || tokens.iter().any(|&x| x as usize >= self.cfg.vocab_size)
                        {
                            return Err(
                                "expected valid reference tokens and fixed output limits".into()
                            );
                        }
                    }
                    // Maintain FIFO when capacity is fragmented. A request
                    // which fits alone must eventually enter as others finish.
                    // No further messages are dequeued while one is waiting.
                    let kv = if let Some(a) = &mut arena {
                        let Some(base) = a.take(request.prompt.len() + request.limit) else {
                            debug_assert!(free.len() < capacity);
                            deferred = Some(request);
                            stats.deferred_admissions += 1;
                            break;
                        };
                        stats.peak_reserved_tokens = stats.peak_reserved_tokens.max(a.used());
                        base
                    } else {
                        stats.peak_reserved_tokens = stats
                            .peak_reserved_tokens
                            .max((capacity - free.len() + 1) * self.max_seq_len);
                        available.pop_front().unwrap()
                    };
                    if free.len() < capacity && stats.admitted >= capacity && refill {
                        stats.replacements += 1;
                    }
                    let id = free.pop().unwrap();
                    rows[id] = Some(Row {
                        admission: stats.admitted,
                        kv,
                        request,
                        pos: 0,
                        generated: 0,
                        token: 0,
                    });
                    prefill.push_back(id);
                    stats.admitted += 1;
                    stats.max_active = stats.max_active.max(capacity - free.len());
                }
            }
            if free.len() == capacity && closed {
                if reference.is_some_and(|tokens| tokens.len() != stats.admitted) {
                    return Err("unexpected live reference count".into());
                }
                return Ok(stats);
            }
            let mut idle = flights.iter().filter(|f| f.rows.is_empty()).count();
            for (slot, flight) in flights.iter_mut().enumerate() {
                if !flight.rows.is_empty() || (prefill.is_empty() && decode.is_empty()) {
                    continue;
                }
                let prefill_cap = if decode.is_empty() {
                    idle_cap
                } else {
                    let limit = budget.limit(if self.mix_live {
                        decode.len().div_ceil(idle)
                    } else {
                        0
                    });
                    if !prefill.is_empty() {
                        stats.min_busy_cap = Some(stats.min_busy_cap.unwrap_or(limit).min(limit));
                        stats.max_busy_cap = Some(stats.max_busy_cap.unwrap_or(limit).max(limit));
                    }
                    limit
                };
                let (decoders, prompts) = step_size(
                    prefill.len(),
                    decode.len(),
                    idle,
                    prefill_cap,
                    self.mix_live,
                    prefer_decode,
                );
                let decoding = prompts == 0;
                prefer_decode = !decoding;
                idle -= 1;
                let mut meta = MicrobatchMeta {
                    slot,
                    step_id: self.next_step_id,
                    n_tokens: 0,
                    token_ids: vec![],
                    positions: vec![],
                    seq_ids: vec![],
                    sample_indices: vec![],
                    sample_all_sequential: decoding,
                    overlap: self.overlap,
                    ring: self.ring,
                    boundary: self.boundary,
                    plan: self.plan,
                    v_stage: 0,
                };
                self.next_step_id += 1;
                flight.step = meta.step_id;
                let step_cap = if decoding {
                    self.max_batch_tokens
                } else {
                    prefill_cap
                };
                for i in 0..decoders + prompts {
                    let budget = step_cap.saturating_sub(meta.token_ids.len());
                    if budget == 0 {
                        break;
                    }
                    let is_decode = i < decoders;
                    let ready = if is_decode { &mut decode } else { &mut prefill };
                    let id = ready.pop_front().unwrap();
                    let row = rows[id].as_mut().unwrap();
                    let count = if is_decode {
                        meta.token_ids.push(row.token);
                        1
                    } else {
                        let count = budget.min(row.request.prompt.len() - row.pos);
                        meta.token_ids
                            .extend_from_slice(&row.request.prompt[row.pos..row.pos + count]);
                        count
                    };
                    meta.seq_ids.extend(std::iter::repeat_n(row.kv, count));
                    meta.positions
                        .extend((row.pos..row.pos + count).map(|p| p as u32));
                    row.pos += count;
                    flight.rows.push(id);
                    if row.pos >= row.request.prompt.len() {
                        meta.sample_indices.push((meta.token_ids.len() - 1) as u32);
                        flight.sampled.push(id);
                    }
                }
                meta.n_tokens = meta.token_ids.len();
                // Preserve the live scheduler's admission order and cap. Use
                // two complete sublayers when there are enough actual rows.
                // A span crossing the split is safe: both KV scatters execute
                // in token order on the same compute stream.
                if self.plan.pair_chunks && !decoding {
                    let first = (prefill_cap / 2) & !7;
                    if first >= 32 && meta.n_tokens >= first + 32 {
                        meta.plan.split = first;
                    }
                }
                if decoders > 0 {
                    let served = decoders.min(meta.n_tokens);
                    stats.decode_steps += 1;
                    stats.decode_rows += served;
                    stats.max_rows = stats.max_rows.max(served);
                    stats.mixed_steps += usize::from(!decoding);
                }
                if !decoding {
                    stats.prefill_steps += 1;
                }
                if !decoding && self.live_target_ms.is_some() {
                    flight.observe = Some((Instant::now(), meta.n_tokens));
                }
                self.dispatch_stage0(meta)?;
            }
            let (slot, step, rank, shard) =
                match self.coord_rx.recv().map_err(|_| "worker disconnected")? {
                    WorkerOutput::Error(e) => return Err(e),
                    WorkerOutput::ChunkDone {
                        slot,
                        step_id,
                        tp_rank,
                    } => (slot, step_id, tp_rank, None),
                    WorkerOutput::Sampled {
                        slot,
                        step_id,
                        tp_rank,
                        vals,
                        ids,
                    } => (slot, step_id, tp_rank, Some((tp_rank, vals, ids))),
                };
            let f = flights.get_mut(slot).ok_or("bad slot")?;
            if f.rows.is_empty()
                || f.step != step
                || rank >= self.parallel.tp_size
                || f.ranks.contains(&rank)
                || shard.is_some() == f.sampled.is_empty()
            {
                return Err("stale or duplicate completion".into());
            }
            f.ranks.push(rank);
            if let Some(s) = shard {
                if s.1.len() != f.sampled.len() || s.2.len() != f.sampled.len() {
                    return Err("bad sample count".into());
                }
                f.shards.push(s);
            }
            if f.ranks.len() != self.parallel.tp_size {
                continue;
            }
            if let Some((start, size)) = f.observe.take() {
                budget.observe(size, start.elapsed());
            }
            for &id in &f.rows {
                let r = rows[id].as_ref().unwrap();
                if r.pos < r.request.prompt.len() {
                    prefill.push_back(id);
                }
            }
            if !f.sampled.is_empty() {
                let at = Instant::now();
                for (&id, token) in f.sampled.iter().zip(reduce_argmax(&f.shards)) {
                    let r = rows[id].as_mut().unwrap();
                    r.generated += 1;
                    r.token = reference.map_or(token, |rows| rows[r.admission][r.generated - 1]);
                    let last = r.generated == r.request.limit
                        || (r.request.stop_on_eos && self.cfg.eos_token_ids.contains(&token));
                    if r.request
                        .reply
                        .send(Ok(Token {
                            id: token,
                            last,
                            at,
                        }))
                        .is_err()
                        || last
                    {
                        if let Some(a) = &mut arena {
                            a.release(r.kv, r.request.prompt.len() + r.request.limit);
                        } else if pool == capacity {
                            available.push_front(r.kv)
                        } else {
                            available.push_back(r.kv)
                        }
                        rows[id] = None;
                        free.push(id);
                    } else {
                        decode.push_back(id);
                    }
                }
            }
            f.rows.clear();
            f.ranks.clear();
            f.sampled.clear();
            f.shards.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PromptBudget, step_size};

    #[test]
    fn prompt_budget_responds_to_full_steps_only() {
        use std::time::Duration;
        let mut p = PromptBudget::new(1024, Some(200));
        p.observe(16, Duration::from_millis(70));
        assert_eq!(p.limit(0), 1024);
        p.observe(1024, Duration::from_millis(400));
        assert_eq!(p.limit(0), 448);
        assert_eq!(p.limit(500), 501);
        assert_eq!(p.limit(2000), 1024);
        p.observe(448, Duration::from_millis(70));
        assert_eq!(p.limit(20), 896);
        p.observe(896, Duration::from_secs(10));
        assert_eq!(p.limit(22), 64);
        let mut fixed = PromptBudget::new(713, None);
        fixed.observe(713, Duration::from_secs(10));
        assert_eq!(fixed.limit(8), 713);
        let mut small = PromptBudget::new(13, Some(1));
        small.observe(10, Duration::from_secs(1));
        assert_eq!(small.limit(11), 13);
    }

    #[test]
    fn mixed_steps_keep_a_prompt_row_and_partition_decode() {
        assert_eq!(step_size(7, 25, 2, 64, true, false), (13, 4));
        assert_eq!(step_size(7, 25, 1, 8, true, true), (7, 7));
        assert_eq!(step_size(7, 25, 1, 1, true, true), (25, 0));
        assert_eq!(step_size(7, 25, 1, 1, true, false), (0, 7));
    }

    #[test]
    fn homogeneous_steps_keep_graph_eligibility() {
        for mix in [false, true] {
            assert_eq!(step_size(0, 15, 4, 5, mix, false), (4, 0));
            assert_eq!(step_size(15, 0, 4, 5, mix, true), (0, 4));
        }
        assert_eq!(step_size(9, 15, 4, 8, false, false), (0, 3));
        assert_eq!(step_size(9, 15, 4, 8, false, true), (4, 0));
    }
}
