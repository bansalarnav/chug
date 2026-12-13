//! Matched TP2+PP2 trials. Both schedules use the same tuning and graph cache.
use chug::distributed::topology::ParallelConfig;
use chug::engine::pipeline::PipelineEngine;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let model = Path::new(&args[1]);
    let prefill = match args[2].as_str() {
        "prefill" => true,
        "decode" => false,
        _ => return Err("expected prefill or decode".into()),
    };
    let points: Vec<usize> = args[3]
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let max = *points.iter().max().ok_or("no points")?;
    let parallel = ParallelConfig::new(2, 2, vec![0, 1, 2, 3])?;
    let mut engine = PipelineEngine::load(
        model,
        parallel,
        if prefill { 1 } else { max },
        if prefill { max + 16 } else { 256 },
        if prefill { 2048 } else { 1024 },
    )?;
    println!("phase,concurrency,input_tokens,output_tokens,trial,engine,elapsed_s,tok_s");
    for (i, point) in points.into_iter().enumerate() {
        let (c, input, output) = if prefill {
            (1, point, 1)
        } else {
            (point, 128, 128)
        };
        let prompts: Vec<Vec<u32>> = (0..c)
            .map(|r| {
                (0..input)
                    .map(|t| 1000 + ((131 * r + 17 * t) % 30000) as u32)
                    .collect()
            })
            .collect();
        // Prime both graph slots and the per-shape kernels before timing.
        engine.generate_batch(&prompts, output.min(4), false)?;
        for trial in 0..3 {
            let first = (trial + i) % 2 == 1;
            let mut reference = None;
            for overlap in [first, !first] {
                engine.set_pipeline_schedule(2, overlap)?;
                let res = engine.generate_batch(&prompts, output, false)?;
                assert_eq!(res.total_output_tokens, c * output);
                if let Some(ref tokens) = reference {
                    assert_eq!(tokens, &res.output_tokens, "schedule mismatch at {point}");
                }
                reference = Some(res.output_tokens);
                let elapsed = res.total_elapsed_s;
                let rate = (if prefill { input } else { c * output }) as f64 / elapsed;
                let name = if overlap { "split" } else { "original" };
                println!(
                    "{},{c},{input},{output},{trial},{name},{elapsed:.6},{rate:.3}",
                    args[2]
                );
            }
        }
    }
    Ok(())
}
