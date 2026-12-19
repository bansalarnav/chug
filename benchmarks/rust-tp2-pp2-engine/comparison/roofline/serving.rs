//! Saturated and paced streams with heterogeneous decode lengths and KV slot
//! reuse. Measure each request from its scheduled arrival (queueing included).
use super::{Workload, diff, env_num, median, set_mode};
use chug::engine::pipeline::{PipelineEngine, live::Request};
use std::{
    env,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

fn p95(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(v.len() * 95).div_ceil(100) - 1]
}

struct Round {
    rate: f64,
    elapsed: f64,
    first: Vec<f64>,
    total: Vec<f64>,
    gaps: Vec<f64>,
    outputs: Vec<Vec<u32>>,
    stats: chug::engine::pipeline::live::Stats,
}

fn run(
    engine: &mut PipelineEngine,
    inputs: &[Vec<u32>],
    limits: &[usize],
    cap: usize,
    period: u64,
    fixed: Option<&[Vec<u32>]>,
) -> Result<Round, String> {
    let (tx, rx) = mpsc::channel();
    let mut readers = Vec::new();
    let mut waiting = Vec::new();
    for (i, p) in inputs.iter().enumerate() {
        let (reply, read) = mpsc::channel();
        readers.push(read);
        let request = Request {
            prompt: p.clone(),
            limit: limits[i],
            stop_on_eos: false,
            reply,
        };
        if period == 0 {
            tx.send(request).map_err(|_| "send failed")?;
        } else {
            waiting.push(request);
        }
    }
    let serve = |engine: &mut PipelineEngine, rx| match fixed {
        Some(reference) => engine.score_live_prefixes(rx, cap, reference),
        None => engine.serve(rx, cap, true),
    };
    let start = Instant::now();
    let at = |i: usize| start + Duration::from_micros(period * i as u64);
    let stats = if period == 0 {
        drop(tx);
        serve(engine, rx)?
    } else {
        thread::scope(|s| {
            s.spawn(move || {
                for (i, r) in waiting.into_iter().enumerate() {
                    thread::sleep(at(i).saturating_duration_since(Instant::now()));
                    if tx.send(r).is_err() {
                        break;
                    }
                }
            });
            serve(engine, rx)
        })?
    };
    let elapsed = start.elapsed().as_secs_f64();
    let mut first = vec![];
    let mut total = vec![];
    let mut outputs = vec![];
    let mut gaps = vec![];
    for (i, read) in readers.into_iter().enumerate() {
        let mut out = vec![];
        let mut prev = at(i);
        for item in read {
            let t = item?;
            let delta = t.at.duration_since(prev).as_secs_f64() * 1000.;
            if out.is_empty() {
                first.push(delta);
            } else {
                gaps.push(delta);
            }
            prev = t.at;
            out.push(t.id);
            assert_eq!(t.last, out.len() == limits[i]);
        }
        assert_eq!(out.len(), limits[i]);
        total.push(prev.duration_since(at(i)).as_secs_f64() * 1000.);
        outputs.push(out);
    }
    assert_eq!(stats.admitted, inputs.len());
    Ok(Round {
        rate: limits.iter().sum::<usize>() as f64 / elapsed,
        elapsed,
        first,
        total,
        gaps,
        outputs,
        stats,
    })
}

pub(super) fn benchmark(
    engine: &mut PipelineEngine,
    jobs: &[(usize, usize, usize)],
    text: &Workload,
    modes: &[&str],
    reps: usize,
    chunk: usize,
    cap: usize,
) -> Result<(), String> {
    let period = env_num("ARRIVAL_US", 0)? as u64;
    let check = env_num("AGREEMENT", 0)? != 0;
    println!(
        "tp,pp,capacity,requests,max_prompt,max_output,period_us,rep,mode,rate,ms,first50_ms,first95_ms,last50_ms,last95_ms,gap50_ms,gap95_ms,input_tokens,output_tokens,diff_tokens,diff_requests,replacements,prefill_steps,decode_steps,decode_rows,max_rows,mixed_steps,reference,min_busy,max_busy,fixed_diff,fixed_requests,kv_budget,max_active,peak_reserved,deferrals,hash"
    );
    for &(c, n, out) in jobs {
        if out < 2 {
            return Err("stream jobs need at least two output tokens".into());
        }
        let inputs = text.prompts(c, n)?;
        let limits: Vec<_> = (0..c).map(|i| 2 + (i * 13 + 7) % (out - 1)).collect();
        let warm = c.min(cap);
        let mut order = modes.to_vec();
        for &mode in modes {
            set_mode(engine, mode, chunk)?;
            run(
                engine,
                &inputs[..warm],
                &vec![out.min(4); warm],
                cap,
                0,
                None,
            )?;
        }
        let mut reference = None;
        for rep in 0..reps {
            for &mode in &order {
                set_mode(engine, mode, chunk)?;
                let r = run(engine, &inputs, &limits, cap, period, None)?;
                let (dt, dr) = diff(
                    reference.get_or_insert_with(|| r.outputs.clone()),
                    &r.outputs,
                );
                let (fixed_diff, fixed_req) = if check {
                    let reference = reference.as_ref().unwrap();
                    let scored = run(engine, &inputs, &limits, cap, period, Some(reference))?;
                    let (n, k) = diff(reference, &scored.outputs);
                    (n.to_string(), k.to_string())
                } else {
                    (String::new(), String::new())
                };
                let s = r.stats;
                assert_eq!(s.decode_rows, limits.iter().sum::<usize>() - c);
                println!(
                    "{},{},{cap},{c},{n},{out},{period},{rep},{mode},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{dt},{dr},{},{},{},{},{},{},{},{},{},{fixed_diff},{fixed_req},{},{},{},{},{:016x}",
                    engine.parallel.tp_size,
                    engine.parallel.pp_size,
                    r.rate,
                    r.elapsed * 1000.,
                    median(r.first.clone()),
                    p95(r.first),
                    median(r.total.clone()),
                    p95(r.total),
                    median(r.gaps.clone()),
                    p95(r.gaps),
                    inputs.iter().map(Vec::len).sum::<usize>(),
                    limits.iter().sum::<usize>(),
                    s.replacements,
                    s.prefill_steps,
                    s.decode_steps,
                    s.decode_rows,
                    s.max_rows,
                    s.mixed_steps,
                    modes[0],
                    s.min_busy_cap.unwrap_or(0),
                    s.max_busy_cap.unwrap_or(0),
                    engine.kv_capacity_tokens(),
                    s.max_active,
                    s.peak_reserved_tokens,
                    s.deferred_admissions,
                    super::token_hash(&r.outputs)
                );
                if dt > 0 && env::var("STRICT").as_deref() != Ok("0") {
                    return Err(format!("{mode} differs at {dt} generated tokens"));
                }
            }
            order.rotate_left(1);
        }
    }
    Ok(())
}
