//! Matched throughput runs. One model load and one cuBLASLt plan table per topology.
mod agreement;
mod serving;
mod small;
mod workload;
use workload::Workload;

use chug::distributed::topology::ParallelConfig;
use chug::engine::pipeline::PipelineEngine;
use std::{env, path::Path};

fn env_num(key: &str, default: usize) -> Result<usize, String> {
    env::var(key).map_or(Ok(default), |v| v.parse().map_err(|_| format!("bad {key}")))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5
}
fn token_hash(tokens: &[Vec<u32>]) -> u64 {
    tokens
        .iter()
        .flatten()
        .fold(14695981039346656037u64, |h, &token| {
            (h ^ u64::from(token)).wrapping_mul(1099511628211)
        })
}
fn diff(a: &[Vec<u32>], b: &[Vec<u32>]) -> (usize, usize) {
    assert_eq!(a.len(), b.len());
    let mut positions = 0;
    let mut requests = 0;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len());
        positions += x.iter().zip(y).filter(|(x, y)| x != y).count();
        requests += usize::from(x != y);
    }
    (positions, requests)
}

struct Trace {
    activity: unsafe extern "C" fn(i32),
    clock: unsafe extern "C" fn() -> u64,
}
impl Trace {
    fn load() -> Result<Self, String> {
        let p = libloading::os::unix::Library::this();
        unsafe {
            Ok(Self {
                activity: *p.get(b"ring_activity\0").map_err(|e| e.to_string())?,
                clock: *p.get(b"roof_time\0").map_err(|e| e.to_string())?,
            })
        }
    }
    fn now(&self) -> u64 {
        unsafe { (self.clock)() }
    }
}

fn set_mode(engine: &mut PipelineEngine, mode: &str, capacity: usize) -> Result<(), String> {
    // Keep one weight/plan table for every variant, including the original
    // one-chunk schedule. Limits can shrink but cannot grow allocated storage.
    let (mode, target) = match mode.split_once('~') {
        None => (mode, None),
        Some((left, n)) => (
            left,
            Some(n.parse::<usize>().map_err(|_| "bad latency target")?),
        ),
    };
    engine.set_live_target_ms(target)?;
    let (mode, busy) = match mode.split_once('/') {
        None => (mode, None),
        Some((mode, n)) => (mode, Some(n.parse::<usize>().map_err(|_| "bad busy cap")?)),
    };
    engine.set_busy_prefill_cap(busy)?;
    let (name, limit) = match mode.split_once('@') {
        None => (mode, capacity),
        Some((name, rows)) => (name, rows.parse::<usize>().map_err(|_| "bad chunk limit")?),
    };
    if limit == 0 || limit > capacity {
        return Err("chunk limit exceeds allocation".into());
    }
    engine.max_batch_tokens = limit;
    engine.set_mix_live(name.split('+').any(|v| v == "mixed"));
    engine.set_balance_prefill(name.split('+').any(|v| v == "balance"));
    let kernels = name
        .split('+')
        .filter(|&v| v != "balance" && v != "mixed")
        .collect::<Vec<_>>();
    engine.set_kernels(
        if kernels.is_empty() {
            "base".into()
        } else {
            kernels.join("+")
        }
        .as_str(),
    )
}
fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() == 2 && args[1] == "--rope-check" {
        return small::rope();
    }
    if args.len() == 2 && args[1] == "--small-check" {
        return small::run();
    }
    if args.len() != 4 {
        return Err("expected MODEL TP CxINPUTxOUTPUT,...".into());
    }
    let tp = args[2].parse::<usize>().map_err(|e| e.to_string())?;
    if ![1, 2, 4].contains(&tp) {
        return Err("expected 1,2,4".into());
    }
    let pp = 4 / tp;
    let jobs = args[3]
        .split(',')
        .map(|s| {
            let nums = s
                .split('x')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            if let [c, p, o] = nums[..]
                && c > 0
                && p > 0
                && o > 0
            {
                Ok((c, p, o))
            } else {
                Err("bad job".to_string())
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let trace = if env_num("TRACE", 0)? != 0 {
        Some(Trace::load()?)
    } else {
        None
    };
    let reps = env_num("REPS", if trace.is_some() { 1 } else { 3 })?;
    let live = env_num("LIVE_CAP", 0)?;
    let max_c = env_num(
        "CAP",
        if live > 0 {
            live
        } else {
            jobs.iter().map(|j| j.0).max().unwrap()
        },
    )?;
    let required = jobs
        .iter()
        .map(|j| j.1.checked_add(j.2))
        .collect::<Option<Vec<_>>>()
        .ok_or("prompt plus output size overflow")?
        .into_iter()
        .max()
        .ok_or("empty jobs")?;
    let len = env_num("LEN", required)?;
    if len < required
        || reps == 0
        || max_c == 0
        || live > max_c
        || (live == 0 && jobs.iter().any(|j| j.0 > max_c))
    {
        return Err("insufficient LEN, CAP or REPS for requested jobs".into());
    }
    let chunk = env_num("CHUNK", 512)?;
    if chunk == 0 {
        return Err("empty CHUNK".into());
    }
    let mut engine = PipelineEngine::load(
        Path::new(&args[1]),
        ParallelConfig::new(tp, pp, vec![0, 1, 2, 3])?,
        max_c,
        len,
        chunk,
    )?;
    let modes = env::var("MODES").unwrap_or_else(|_| "dma".into());
    let modes = modes.split(',').collect::<Vec<_>>();
    if modes.iter().any(|name| name.is_empty())
        || modes.iter().collect::<std::collections::HashSet<_>>().len() != modes.len()
    {
        return Err("empty or duplicate MODES entry".into());
    }
    let text = Workload::load(Path::new(&args[1]), engine.cfg.vocab_size)?;
    if env_num("FORCE_CORPUS", 0)? != 0 {
        if trace.is_some() || live > 0 {
            return Err("corpus scoring requires untimed fixed batches".into());
        }
        return agreement::score(&mut engine, &jobs, &text, &modes, chunk);
    }
    if env_num("AGREEMENT", 0)? != 0 && live == 0 {
        if trace.is_some() {
            return Err("agreement uses untimed fixed bursts".into());
        }
        return agreement::check(&mut engine, &jobs, &text, &modes, chunk);
    }
    if live > 0 {
        return serving::benchmark(&mut engine, &jobs, &text, &modes, reps, chunk, live);
    }
    let workload = text.name();
    let mut cache = Vec::new();
    // Warm all shapes before enabling CUPTI. The decode graph key includes the mode.
    for &(c, n, _) in &jobs {
        let input = text.prompts(c, n)?;
        for &mode in &modes {
            set_mode(&mut engine, mode, chunk)?;
            engine.generate_batch(&input, 5.min(len - n), false)?;
        }
        cache.push(input);
    }
    if let Some(t) = &trace {
        unsafe {
            (t.activity)(1);
        }
    }
    println!(
        "tp,pp,chunk,c,prompt,output,rep,mode,rate,ms,first50_ms,first_last_ms,decode_interval_ms,last50_ms,diff_tokens,diff_requests,start_ns,end_ns,workload,input_tokens,diff_first,hash,repeat_diff,tpot50_ms,tpot95_ms,first95_ms,last95_ms,kv_budget"
    );
    for (&(c, n, out), input) in jobs.iter().zip(&cache) {
        let mut reference = None;
        let mut order = modes.clone();
        let tokens: usize = input.iter().map(Vec::len).sum();
        let mut hashes = std::collections::HashMap::new();
        for rep in 0..reps {
            for &mode in &order {
                set_mode(&mut engine, mode, chunk)?;
                let start = trace.as_ref().map_or(0, Trace::now);
                let r = engine.generate_batch(input, out, false)?;
                let end = trace.as_ref().map_or(0, Trace::now);
                assert_eq!(r.total_output_tokens, c * out);
                assert!(r.output_tokens.iter().all(|row| row.len() == out));
                let (dt, dr) = diff(
                    reference.get_or_insert_with(|| r.output_tokens.clone()),
                    &r.output_tokens,
                );
                let first_diff = reference
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(&r.output_tokens)
                    .filter(|(a, b)| a[0] != b[0])
                    .count();
                let hash = token_hash(&r.output_tokens);
                let changed = usize::from(*hashes.entry(mode).or_insert(hash) != hash);
                let last = r.ttft_ms.iter().copied().fold(0., f64::max);
                let ms = r.total_elapsed_s * 1000.;
                let interval = if out > 1 {
                    (ms - last) / ((out - 1) as f64)
                } else {
                    0.
                };
                let p95 = |mut values: Vec<f64>| {
                    values.sort_by(f64::total_cmp);
                    values[(values.len() * 95).div_ceil(100) - 1]
                };
                println!(
                    "{tp},{pp},{chunk},{c},{n},{out},{rep},{mode},{:.4},{ms:.4},{:.4},{last:.4},{interval:.5},{:.4},{dt},{dr},{start},{end},{workload},{tokens},{first_diff},{hash:016x},{changed},{:.5},{:.5},{:.4},{:.4},{}",
                    r.aggregate_output_tok_s,
                    median(r.ttft_ms.clone()),
                    median(r.e2e_ms.clone()),
                    median(r.tpot_ms.clone()),
                    p95(r.tpot_ms),
                    p95(r.ttft_ms),
                    p95(r.e2e_ms),
                    engine.kv_capacity_tokens()
                );
                if dt > 0 && env_num("STRICT", 1)? != 0 {
                    return Err(format!("{mode} at {c} differs at {dt} positions"));
                }
            }
            order.rotate_left(1);
        }
    }
    if let Some(t) = trace {
        unsafe {
            (t.activity)(0);
        }
    }
    Ok(())
}
