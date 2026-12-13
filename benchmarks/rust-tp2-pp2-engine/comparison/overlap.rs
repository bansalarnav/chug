//! Interleaved end-to-end trials on one set of resident weights.
use chug::distributed::topology::ParallelConfig;
use chug::engine::pipeline::PipelineEngine;
use chug::engine::worker::ProjectionTiles;
use std::path::Path;
use std::time::Instant;

type Tokens = Vec<Vec<u32>>;
type Result<T> = std::result::Result<T, String>;

fn prompts(count: usize, short: usize, long: usize) -> Tokens {
    (0..count)
        .map(|r| {
            let len = if r < count / 2 { short } else { long };
            (0..len)
                .map(|t| 1000 + ((r * 131 + t * 17) % 30000) as u32)
                .collect()
        })
        .collect()
}

fn burst(engine: &mut PipelineEngine, batch: &[Vec<u32>], n: usize) -> Result<Tokens> {
    let res = engine.generate_batch(batch, n, false)?;
    if res.output_tokens.iter().any(|row| row.len() != n) || res.output_tokens.len() != batch.len()
    {
        return Err("incomplete output".into());
    }
    Ok(res.output_tokens)
}

// Use the same prompts in different arrival orders. Measure short and long
// requests separately because equal throughput can hide a latency tradeoff.
fn order_test(model: &Path, count: usize, output: usize, reps: usize) -> Result<()> {
    let topology = ParallelConfig::new(2, 2, vec![0, 1, 2, 3])?;
    let mut engine = PipelineEngine::load(model, topology, count, 512 + output, 1024)?;
    let batch = prompts(count, 128, 512);
    let half = count / 2;
    println!(
        "order,count,output,trial,balanced,tokens_per_s,short_mean_ttft_ms,long_mean_ttft_ms,mismatches"
    );
    for order in ["grouped", "alternating", "shuffled"] {
        let mut ids: Vec<_> = (0..count).collect();
        if order == "alternating" {
            ids = (0..half).flat_map(|i| [i, i + half]).collect();
        } else if order == "shuffled" {
            let mut seed = 17u32;
            for i in (1..count).rev() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ids.swap(i, (seed as usize) % (i + 1));
            }
        }
        let requests: Tokens = ids.iter().map(|&i| batch[i].clone()).collect();
        let mut reference = None;
        for trial in 0..=reps {
            let first = trial % 2 == 0 && trial != 0;
            for balance in [first, !first] {
                engine.set_balance_prefill(balance);
                let result = engine.generate_batch(
                    &requests,
                    if trial == 0 { 4.min(output) } else { output },
                    false,
                )?;
                if trial == 0 {
                    continue;
                }
                let baseline = reference.get_or_insert_with(|| result.output_tokens.clone());
                let diff = baseline
                    .iter()
                    .flatten()
                    .zip(result.output_tokens.iter().flatten())
                    .filter(|(a, b)| a != b)
                    .count();
                let mean = |len| {
                    requests
                        .iter()
                        .zip(&result.ttft_ms)
                        .filter(|(p, _)| p.len() == len)
                        .map(|(_, t)| *t)
                        .sum::<f64>()
                        / half as f64
                };
                println!(
                    "{order},{count},{output},{trial},{balance},{:.3},{:.3},{:.3},{diff}",
                    result.aggregate_output_tok_s,
                    mean(128),
                    mean(512)
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, model, mode, points, output, reps] = args.as_slice() else {
        return Err(
            "usage: overlap MODEL pp|mixed|order|tp2|tp4|tp4-decode|tp4-only POINTS OUTPUT REPS"
                .into(),
        );
    };
    let points: Vec<usize> = points
        .split(',')
        .map(|x| x.parse().map_err(|_| "bad point"))
        .collect::<std::result::Result<_, _>>()?;
    let output: usize = output.parse().map_err(|_| "bad output")?;
    let reps: usize = reps.parse().map_err(|_| "bad reps")?;
    let max = *points.iter().max().ok_or("no points")?;
    if mode == "order" {
        if points.len() != 1 || max == 0 || max % 2 != 0 || output == 0 || reps == 0 {
            return Err(
                "order requires one positive, even count and positive output and reps".into(),
            );
        }
        return order_test(Path::new(model), max, output, reps);
    }
    let mixed = mode == "mixed";
    let lanes = mixed || mode == "pp";
    let prefill = mode == "tp2" || mode == "tp4";
    if (!lanes && !prefill && mode != "tp4-decode" && mode != "tp4-only")
        || output == 0
        || reps == 0
        || points.iter().any(|&c| c == 0 || (lanes && c % 2 != 0))
    {
        return Err("invalid mode or sizes (use even lane counts)".into());
    }
    let tp = if mode.starts_with("tp4") { 4 } else { 2 };
    let topology = ParallelConfig::new(tp, 4 / tp, vec![0, 1, 2, 3])?;
    let cap = if prefill { 1 } else { max };
    let length = if prefill {
        max
    } else if mixed {
        512
    } else {
        128
    };
    let mut primary = PipelineEngine::load(Path::new(model), topology, cap, length + output, 1024)?;
    let mut secondary = if lanes {
        Some(primary.fork_lane(cap / 2, length + output)?)
    } else {
        None
    };
    println!("mode,point,output,trial,schedule,seconds,tokens_per_s,mismatches_vs_baseline");
    for point in points {
        let batch = if prefill {
            prompts(1, point, point)
        } else {
            prompts(point, 128, length)
        };
        let units = if prefill { point } else { output * point };
        let mut schedules = if lanes {
            vec!["original", "split", "dual", "dual_pp"]
        } else {
            vec!["original", "serial_tiles", "overlap_tiles"]
        };
        if mixed {
            schedules.push("balanced");
        }
        if std::env::var("CHUG_LANE_TRACE").as_deref() == Ok("1") && lanes {
            schedules = vec!["dual"];
        }
        let tile = if mode == "tp4-decode" || mode == "tp4-only" {
            64
        } else if tp == 2 {
            256
        } else {
            512
        };
        // A smaller GEMM can round differently. Compare four microbatches
        // with the exact same shapes executed sequentially as a control.
        let four_reference = if schedules.contains(&"dual_pp") {
            primary.set_balance_prefill(false);
            primary.set_pipeline_schedule(2, true)?;
            let (left, right) = batch.split_at(point / 2);
            let mut tokens = burst(&mut primary, left, output)?;
            tokens.extend(burst(&mut primary, right, output)?);
            Some(tokens)
        } else {
            None
        };
        let mut reference = None;
        let mut serial = None;
        for trial in 0..=reps {
            let n = if trial == 0 { output.min(4) } else { output };
            for &name in &schedules {
                let two = name.starts_with("dual");
                let slots = if tp == 4 || name == "dual" { 1 } else { 2 };
                let rows = if name.ends_with("tiles") { tile } else { 0 };
                primary.set_balance_prefill(name == "balanced");
                primary.set_pipeline_schedule(slots, name != "original" || !lanes)?;
                primary.set_projection_tiles(ProjectionTiles {
                    rows,
                    overlap: name == "overlap_tiles",
                    decode_only: mode == "tp4-only",
                })?;
                let start = Instant::now();
                let out = if two {
                    let secondary = secondary.as_mut().unwrap();
                    let (left, right) = batch.split_at(point / 2);
                    let (a, b) = primary.generate_concurrent(secondary, left, right, n)?;
                    let mut tokens = a.output_tokens;
                    tokens.extend(b.output_tokens);
                    if tokens.len() != point || tokens.iter().any(|row| row.len() != n) {
                        return Err("incomplete concurrent batch".into());
                    }
                    tokens
                } else {
                    burst(&mut primary, &batch, n)?
                };
                let seconds = start.elapsed().as_secs_f64();
                if trial == 0 {
                    continue;
                }
                let baseline = reference.get_or_insert_with(|| out.clone());
                let diff = out
                    .iter()
                    .flatten()
                    .zip(baseline.iter().flatten())
                    .filter(|(a, b)| a != b)
                    .count();
                if matches!(name, "split" | "dual") && diff != 0 {
                    return Err(format!("unexpected lane mismatch {name} {point}: {diff}"));
                }
                if name == "dual_pp" && four_reference.as_ref() != Some(&out) {
                    return Err(format!("four-microbatch mismatch at {point}"));
                }
                if rows != 0 && *serial.get_or_insert_with(|| out.clone()) != out {
                    return Err(format!("tiled result mismatch {name} {point}"));
                }
                println!(
                    "{mode},{point},{output},{trial},{name},{seconds:.6},{:.3},{diff}",
                    units as f64 / seconds
                );
            }
            if trial != 0 {
                schedules.reverse();
            }
        }
    }
    Ok(())
}
