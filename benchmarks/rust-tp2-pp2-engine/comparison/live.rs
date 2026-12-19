use chug::distributed::topology::ParallelConfig;
use chug::engine::pipeline::{PipelineEngine, live::Request};
use std::{
    path::Path,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

fn prompts(c: usize, n: usize) -> Vec<Vec<u32>> {
    (0..c)
        .map(|r| {
            (0..n)
                .map(|t| 1000 + ((r * 131 + t * 17) % 30000) as u32)
                .collect()
        })
        .collect()
}
fn diff(a: &[Vec<u32>], b: &[Vec<u32>]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(l, r)| {
            assert_eq!(l.len(), r.len());
            l.iter().zip(r).filter(|(x, y)| x != y).count()
        })
        .sum()
}
fn quantile(mut times: Vec<f64>, p: f64) -> f64 {
    times.sort_by(f64::total_cmp);
    times[(times.len() as f64 * p).ceil() as usize - 1]
}
fn tp(engine: &mut PipelineEngine) -> Result<(), String> {
    println!("requests,rep,mode,tok_s,seconds,diff_base,diff_local");
    for c in [16, 96] {
        let p = prompts(c, 128);
        let mut order = ["dma", "layer-local", "layer-stream"];
        for mode in order {
            engine.set_boundary(mode)?;
            engine.generate_batch(&prompts(c, 1), 4, false)?;
        }
        for rep in 0..3 {
            let mut out = std::collections::HashMap::new();
            for mode in order {
                engine.set_boundary(mode)?;
                let r = engine.generate_batch(&p, 32, false)?;
                assert!(r.output_tokens.iter().all(|v| v.len() == 32));
                out.insert(mode, r);
            }
            for mode in order {
                let r = &out[mode];
                let d = diff(&r.output_tokens, &out["layer-local"].output_tokens);
                println!(
                    "{c},{rep},{mode},{:.3},{:.6},{},{d}",
                    r.aggregate_output_tok_s,
                    r.total_elapsed_s,
                    diff(&r.output_tokens, &out["dma"].output_tokens)
                );
                if mode == "layer-stream" && d != 0 {
                    return Err("layer reduction mismatch".into());
                }
            }
            order.reverse();
        }
    }
    engine.set_boundary("dma")
}

fn arrivals(engine: &mut PipelineEngine, check: bool) -> Result<(), String> {
    let (tx, rx) = mpsc::channel();
    let mut expected = vec![];
    for (i, len) in [9, 29, 24, 37, 11, 16].into_iter().enumerate() {
        let p = prompts(i + 1, len).pop().unwrap();
        let (reply, read) = mpsc::channel();
        let output = engine
            .generate_batch(std::slice::from_ref(&p), 3, false)?
            .output_tokens
            .pop()
            .unwrap();
        expected.push((read, output));
        tx.send(Request {
            prompt: p,
            limit: 3,
            stop_on_eos: false,
            reply,
        })
        .unwrap();
    }
    drop(tx);
    engine.serve(rx, 2, true)?;
    for (r, e) in expected {
        assert_eq!(r.into_iter().map(|t| t.unwrap().id).collect::<Vec<_>>(), e);
    }
    eprintln!("six mixed requests on two KV rows match isolated generation");
    println!(
        "load,rep,refill,tok_s,elapsed_ms,ttft50_ms,ttft95_ms,latency50_ms,latency95_ms,admitted,replacements,mean_rows,max_rows,diff_cohort"
    );
    for load in ["uniform", "mixed", "staggered"] {
        let mut order = [false, true];
        let c = 48;
        let cap = 16;
        let mut jobs = vec![];
        for i in 0..c {
            let len = if load == "uniform" {
                64
            } else {
                [32, 64, 96, 64][i % 4]
            };
            let limit = if load == "uniform" {
                16
            } else if i % 4 == 3 {
                32
            } else {
                4
            };
            let due = if load == "staggered" {
                Duration::from_millis((i / 8 * 220) as u64)
            } else {
                Duration::ZERO
            };
            let p = (0..len)
                .map(|t| 1000 + ((i * 131 + t * 17) % 30000) as u32)
                .collect::<Vec<_>>();
            jobs.push((p, limit, due));
        }
        if check && load == "uniform" {
            continue;
        }
        for rep in 0..if check { 1 } else { 3 } {
            let mut results = vec![];
            for refill in order {
                let (tx, rx) = mpsc::channel();
                let mut readers = vec![];
                let mut queue = vec![];
                for (p, limit, due) in &jobs {
                    let (reply, read) = mpsc::channel();
                    queue.push((
                        *due,
                        Request {
                            prompt: p.clone(),
                            limit: *limit,
                            stop_on_eos: false,
                            reply,
                        },
                    ));
                    readers.push(read);
                }
                let t = Instant::now();
                let mut iter = queue.into_iter().peekable();
                while iter.peek().is_some_and(|j| j.0.is_zero()) {
                    tx.send(iter.next().unwrap().1).unwrap();
                }
                let producer = thread::spawn(move || {
                    for (due, j) in iter {
                        thread::sleep(due.saturating_sub(t.elapsed()));
                        if tx.send(j).is_err() {
                            break;
                        }
                    }
                });
                let stats = if check && !refill {
                    engine.serve_with_pool(rx, cap, true, c)?
                } else {
                    engine.serve(rx, cap, refill)?
                };
                producer.join().unwrap();
                let mut first = vec![];
                let mut last = vec![];
                let mut end = t;
                let mut output = vec![];
                for (reader, (_, limit, due)) in readers.into_iter().zip(&jobs) {
                    let tokens = reader.into_iter().collect::<Result<Vec<_>, _>>()?;
                    assert_eq!(tokens.len(), *limit);
                    assert!(tokens.last().unwrap().last);
                    let at = tokens.last().unwrap().at;
                    end = end.max(at);
                    first.push(tokens[0].at.duration_since(t + *due).as_secs_f64() * 1000.);
                    last.push(at.duration_since(t + *due).as_secs_f64() * 1000.);
                    output.push(tokens.iter().map(|tok| tok.id).collect::<Vec<_>>());
                }
                let secs = end.duration_since(t).as_secs_f64();
                let rate = output.iter().map(Vec::len).sum::<usize>() as f64 / secs;
                let line = format!(
                    "{load},{rep},{refill},{rate:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{:.2},{}",
                    secs * 1000.,
                    quantile(first.clone(), 0.5),
                    quantile(first, 0.95),
                    quantile(last.clone(), 0.5),
                    quantile(last, 0.95),
                    stats.admitted,
                    stats.replacements,
                    stats.decode_rows as f64 / stats.decode_steps as f64,
                    stats.max_rows
                );
                results.push((refill, line, output));
            }
            let d = diff(&results[0].2, &results[1].2);
            if check {
                eprintln!("{load} fresh vs recycled differences {d}");
                if d != 0 {
                    return Err("KV reuse discrepancy".into());
                }
            }
            for (refill, line, _) in results {
                println!("{line},{}", if refill { d } else { 0 });
            }
            order.reverse();
        }
    }
    Ok(())
}
fn network(args: &[String]) -> Result<(), String> {
    use chug::engine::pipeline::net::Link;
    use std::net::{TcpListener, TcpStream};
    let back = args[2] == "receive";
    let addr = &args[3];
    let mut sockets = Vec::new();
    if back {
        let listener = TcpListener::bind(addr).map_err(|e| e.to_string())?;
        eprintln!("ready {}", listener.local_addr().unwrap());
        for _ in 0..2 {
            sockets.push(listener.accept().map_err(|e| e.to_string())?.0);
        }
    } else {
        for _ in 0..2 {
            sockets.push(TcpStream::connect(addr).map_err(|e| e.to_string())?);
        }
    }
    PipelineEngine::run_node(
        Path::new(&args[1]),
        back as usize,
        sockets,
        96,
        192,
        512,
        |engine, link| {
            let prompt = vec![
                151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 81917, 26753, 13,
                151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271,
            ];
            let fixture = engine.generate_batch(&[prompt], 8, false)?;
            if fixture.output_tokens[0] != [16, 22, 24768, 220, 17, 18, 646, 387] {
                return Err("remote reference mismatch".into());
            }
            eprintln!("remote fixture matched");
            let p = prompts(32, 128);
            let base = engine.generate_batch(&p, 16, false)?.output_tokens;
            println!("mbps,delay_us,rows,rep,tok_s,ttft50_ms,seconds,diff");
            for (mbps, delay_us) in [(0, 0), (10000, 100), (1000, 500)] {
                let mut modes = [0, 64, 16];
                for rep in 0..3 {
                    for rows in modes {
                        *link.write().unwrap() = Link {
                            rows,
                            mbps,
                            delay_us,
                        };
                        let r = engine.generate_batch(&p, 16, false)?;
                        let d = diff(&base, &r.output_tokens);
                        println!(
                            "{mbps},{delay_us},{rows},{rep},{:.3},{:.3},{:.6},{d}",
                            r.aggregate_output_tok_s,
                            quantile(r.ttft_ms, 0.5),
                            r.total_elapsed_s
                        );
                        if d != 0 {
                            return Err("TCP tile mismatch".into());
                        }
                    }
                    modes.rotate_left(1);
                }
            }
            Ok(())
        },
    )
}
fn cut(engine: &mut PipelineEngine) -> Result<(), String> {
    let start = Instant::now();
    let trials = engine.tune_cutlass(&prompts(8, 128), &[8, 48, 128])?;
    eprintln!("calibration took {:.2}s", start.elapsed().as_secs_f64());
    for t in trials {
        eprintln!(
            "tune,{},{},{},{:.4},{}",
            t.rows, t.decode, t.mode, t.ms, t.selected
        );
    }
    println!("requests,rep,mode,tok_s,seconds,ttft50_ms,tpot50_ms,diff_base,diff_local");
    for c in [16, 96, 256] {
        let p = prompts(c, 128);
        let mut modes = [
            "dma",
            "cut-local",
            "cut-peer",
            "cut-local-decode",
            "cut-decode",
            "cut-auto",
        ];
        for rep in 0..3 {
            let mut out = std::collections::HashMap::new();
            for mode in modes {
                engine.set_boundary(mode)?;
                let r = engine.generate_batch(&p, 32, false)?;
                assert!(r.output_tokens.iter().all(|v| v.len() == 32));
                eprintln!("c={c} rep={rep} {mode} {:.2}", r.aggregate_output_tok_s);
                out.insert(mode, r);
            }
            for mode in modes {
                let r = &out[mode];
                let d = diff(&r.output_tokens, &out["cut-local"].output_tokens);
                println!(
                    "{c},{rep},{mode},{:.3},{:.6},{:.3},{:.3},{},{d}",
                    r.aggregate_output_tok_s,
                    r.total_elapsed_s,
                    quantile(r.ttft_ms.clone(), 0.5),
                    quantile(r.tpot_ms.clone(), 0.5),
                    diff(&r.output_tokens, &out["dma"].output_tokens)
                );
                if mode == "cut-decode" && r.output_tokens != out["cut-local-decode"].output_tokens
                {
                    return Err("decode peer output mismatch".into());
                }
                if mode == "cut-peer" && d != 0 {
                    return Err("peer output mismatch".into());
                }
            }
            modes.rotate_left(2);
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 3 {
        return Err("expected MODEL cut|tp|arrivals|check|send|receive".into());
    }
    if matches!(args[2].as_str(), "send" | "receive") {
        if args.len() != 4 {
            return Err("expected host:port".into());
        }
        return network(&args);
    }
    let mut engine = PipelineEngine::load(
        Path::new(&args[1]),
        ParallelConfig::new(2, 2, vec![0, 1, 2, 3])?,
        if args[2] == "cut" { 256 } else { 96 },
        if args[2] == "cut" { 160 } else { 192 },
        512,
    )?;
    match args[2].as_str() {
        "cut" => cut(&mut engine),
        "tp" => tp(&mut engine),
        "arrivals" => arrivals(&mut engine, false),
        "check" => arrivals(&mut engine, true),
        _ => Err("expected cut, tp, arrivals or check".into()),
    }
}
