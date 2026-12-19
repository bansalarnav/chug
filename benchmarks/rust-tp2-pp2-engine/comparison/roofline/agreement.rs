//! Separate exact top-1 disagreement from downstream autoregressive drift.
use super::{Workload, diff, set_mode};
use chug::engine::pipeline::PipelineEngine;

pub(super) fn check(
    engine: &mut PipelineEngine,
    jobs: &[(usize, usize, usize)],
    text: &Workload,
    modes: &[&str],
    chunk: usize,
) -> Result<(), String> {
    let tp = engine.parallel.tp_size;
    let pp = engine.parallel.pp_size;
    println!(
        "tp,pp,chunk,c,prompt,output,input_tokens,reference,mode,positions,free_diff,free_requests,fixed_diff,fixed_requests,first_diff"
    );
    for &(c, n, out) in jobs {
        let input = text.prompts(c, n)?;
        let tokens = input.iter().map(Vec::len).sum::<usize>();
        let first = modes[0];
        set_mode(engine, first, chunk)?;
        let reference = engine.generate_batch(&input, out, false)?.output_tokens;
        for &name in modes {
            set_mode(engine, name, chunk)?;
            let free = engine.generate_batch(&input, out, false)?.output_tokens;
            let fixed = engine
                .score_fixed_prefixes(&input, &reference)?
                .output_tokens;
            let (ft, fr) = diff(&reference, &free);
            let (tt, tr) = diff(&reference, &fixed);
            let mut first_diff = 0;
            for ((target, own), forced) in reference.iter().zip(&free).zip(&fixed) {
                let error = |x: &Vec<u32>| x.iter().zip(target).position(|(a, b)| a != b);
                // Up to and including the first difference, both runs have
                // identical inputs, so the entire prefix must agree.
                if error(own) != error(forced)
                    || own[..=error(own).unwrap_or(out - 1)]
                        != forced[..=error(own).unwrap_or(out - 1)]
                {
                    return Err(format!("inconsistent first difference for {name}"));
                }
                first_diff += usize::from(own[0] != target[0]);
            }
            if fr != tr || (name == first && ft + tt != 0) {
                return Err(format!(
                    "inconsistent reference or request count for {name}"
                ));
            }
            println!(
                "{tp},{pp},{chunk},{c},{n},{out},{tokens},{first},{name},{},{ft},{fr},{tt},{tr},{first_diff}",
                c * out
            );
        }
    }
    Ok(())
}

/// Hold both the prompt and all continuation tokens fixed. This JSONL file
/// stays on the benchmark host. Only aggregate agreement leaves the machine.
pub(super) fn score(
    engine: &mut PipelineEngine,
    jobs: &[(usize, usize, usize)],
    text: &Workload,
    modes: &[&str],
    chunk: usize,
) -> Result<(), String> {
    for &(c, n, out) in jobs {
        let (input, labels): (Vec<_>, Vec<_>) = text.samples(c, n, out)?.into_iter().unzip();
        let mut predictions = std::collections::BTreeMap::new();
        for &name in modes {
            set_mode(engine, name, chunk)?;
            let result = engine.score_fixed_prefixes(&input, &labels)?;
            if result.output_tokens.len() != c
                || result.output_tokens.iter().any(|x| x.len() != out)
            {
                return Err("wrong number of predictions".into());
            }
            predictions.insert(name, result.output_tokens);
        }
        println!(
            "{}",
            serde_json::json!({
                "tp":engine.parallel.tp_size,"chunk":chunk,"prompt":n,"reference":modes[0],
                "input":input,"labels":labels,"predictions":predictions
            })
        );
    }
    Ok(())
}
