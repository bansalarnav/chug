// CLI and benchmark entrypoint for `chug`, a Rust/CUDA TP+PP inference engine.

use std::error::Error;
use std::path::PathBuf;

use chug::distributed::topology::ParallelConfig;
use chug::engine::pipeline::PipelineEngine;
use tokenizers::Tokenizer;

struct CliArgs {
    mode: String,
    model_dir: PathBuf,
    draft_model_dir: PathBuf,
    tp_size: usize,
    pp_size: usize,
    devices: Vec<i32>,
    prompt: String,
    max_tokens: usize,
    input_len: usize,
    output_len: usize,
    concurrencies: Vec<usize>,
    prefill_lengths: Vec<usize>,
    reps: usize,
    max_seqs: usize,
    max_seq_len: usize,
    max_batch_tokens: usize,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        return Err(usage());
    }
    let mode = args[0].clone();
    let mut model_dir = PathBuf::from("/dev/shm/arnavb9-qwen3-32b");
    let mut draft_model_dir = PathBuf::from("/tmp/arnavb9-qwen3-0.6b");
    let mut tp_size = 2usize;
    let mut pp_size = 2usize;
    let mut devices: Option<Vec<i32>> = None;
    let mut prompt = "What is 17 * 23? Explain briefly.".to_string();
    let mut max_tokens = 64usize;
    let mut input_len = 128usize;
    let mut output_len = 128usize;
    let mut concurrencies = vec![1, 16, 32, 48, 64, 80, 96];
    let mut prefill_lengths = vec![128, 512, 1024, 2048, 4096, 8192];
    let mut reps = 3usize;
    let mut max_seqs = 0usize;
    let mut max_seq_len = 0usize;
    let mut max_batch_tokens = 2048usize;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--model" => model_dir = PathBuf::from(next(&mut i)?),
            "--draft-model" => draft_model_dir = PathBuf::from(next(&mut i)?),
            "--tp" => tp_size = next(&mut i)?.parse().map_err(|e| format!("--tp: {e}"))?,
            "--pp" => pp_size = next(&mut i)?.parse().map_err(|e| format!("--pp: {e}"))?,
            "--devices" => {
                let s = next(&mut i)?;
                let mut devs = Vec::new();
                for part in s.split(',') {
                    devs.push(part.trim().parse().map_err(|e| format!("--devices: {e}"))?);
                }
                devices = Some(devs);
            }
            "--prompt" => prompt = next(&mut i)?,
            "--max-tokens" => {
                max_tokens = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--max-tokens: {e}"))?
            }
            "--input-len" => {
                input_len = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--input-len: {e}"))?
            }
            "--output-len" => {
                output_len = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--output-len: {e}"))?
            }
            "--concurrencies" => {
                let s = next(&mut i)?;
                concurrencies = s
                    .split(',')
                    .map(|p| p.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("--concurrencies: {e}"))?;
            }
            "--lengths" => {
                let s = next(&mut i)?;
                prefill_lengths = s
                    .split(',')
                    .map(|p| p.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("--lengths: {e}"))?;
            }
            "--reps" => reps = next(&mut i)?.parse().map_err(|e| format!("--reps: {e}"))?,
            "--max-seqs" => {
                max_seqs = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--max-seqs: {e}"))?
            }
            "--max-seq-len" => {
                max_seq_len = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--max-seq-len: {e}"))?
            }
            "--max-batch-tokens" => {
                max_batch_tokens = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--max-batch-tokens: {e}"))?
            }
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
        i += 1;
    }

    let devices = devices.unwrap_or_else(|| (0..(tp_size * pp_size) as i32).collect());
    Ok(CliArgs {
        mode,
        model_dir,
        draft_model_dir,
        tp_size,
        pp_size,
        devices,
        prompt,
        max_tokens,
        input_len,
        output_len,
        concurrencies,
        prefill_lengths,
        reps,
        max_seqs,
        max_seq_len,
        max_batch_tokens,
    })
}

fn usage() -> String {
    "Usage: chug <generate|verify|bench|pp-bench|ring-bench|ring-profile|boundary-bench|prefill-bench> [options]\n\
     Options:\n\
       --model <dir>              HuggingFace model directory (default: /dev/shm/arnavb9-qwen3-32b)\n\
       --tp <N>                   Tensor parallel size (default: 2)\n\
       --pp <N>                   Pipeline parallel size (default: 2)\n\
       --devices <0,1,2,3>        Ordered GPU IDs grouped by stage then TP rank\n\
       --prompt <text>            Prompt for generate mode\n\
       --max-tokens <N>           Output tokens for generate mode\n\
       --input-len <N>            Prompt tokens for bench mode (default: 128)\n\
       --output-len <N>           Output tokens for bench mode (default: 128)\n\
       --concurrencies <1,16,...> Concurrencies for bench mode\n\
       --lengths <128,512,...>    Prompt lengths for prefill-bench mode\n\
       --reps <N>                 Repetitions per benchmark point (default: 3)\n\
       --max-seqs <N>             Override KV cache max sequences\n\
       --max-seq-len <N>          Override KV cache max sequence length\n\
       --max-batch-tokens <N>     Override max tokens per forward chunk (default: 2048)"
        .to_string()
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };

    let parallel = ParallelConfig::new(args.tp_size, args.pp_size, args.devices.clone())?;

    match args.mode.as_str() {
        "verify" => {
            let max_seqs = if args.max_seqs > 0 { args.max_seqs } else { 4 };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                512
            };
            let mut engine = PipelineEngine::load(
                &args.model_dir,
                parallel,
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;

            // Exact reference fixture `arithmetic` from benchmarks/qwen3-32b/round3/fixtures/reference.json
            let prompt_ids: Vec<u32> = vec![
                151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 81917, 26753, 13,
                151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271,
            ];
            let expected: Vec<u32> = vec![16, 22, 24768, 220, 17, 18, 646, 387];

            // Test both single-request (C=1) and batched (C=4) to verify batched KV indexing & PP ping-pong!
            let res1 = engine.generate_batch(&[prompt_ids.clone()], 8, false)?;
            println!("=== Verify C=1 ===");
            println!("  expected: {:?}", expected);
            println!("  got     : {:?}", res1.output_tokens[0]);
            println!(
                "  ttft={:.2}ms tpot={:.2}ms ({:.2} tok/s)",
                res1.ttft_ms[0],
                res1.tpot_ms[0],
                1000.0 / res1.tpot_ms[0].max(1e-6)
            );

            let res4 = engine.generate_batch(
                &[
                    prompt_ids.clone(),
                    prompt_ids.clone(),
                    prompt_ids.clone(),
                    prompt_ids.clone(),
                ],
                8,
                false,
            )?;
            println!("=== Verify C=4 ===");
            let mut all_match = res1.output_tokens[0] == expected;
            for (i, toks) in res4.output_tokens.iter().enumerate() {
                let eq = *toks == expected;
                all_match &= eq;
                println!("  req[{i}] match={eq} tokens={:?}", toks);
            }

            if let Ok(tok) = Tokenizer::from_file(args.model_dir.join("tokenizer.json")) {
                if let Ok(text) = tok.decode(&res1.output_tokens[0], false) {
                    println!("  decoded : {:?}", text);
                }
            }

            // Identical prompts cannot detect a swapped slot. Vary both operands
            // and compare each request against its own isolated decode.
            let mut distinct = vec![prompt_ids.clone(); 4];
            let mut isolated = Vec::new();
            for (i, prompt) in distinct.iter_mut().enumerate() {
                prompt[7] -= i as u32;
                prompt[11] -= i as u32;
                let single = engine.generate_batch(std::slice::from_ref(prompt), 4, false)?;
                isolated.push(single.output_tokens[0].clone());
            }
            let mixed = engine.generate_batch(&distinct, 4, false)?;
            if mixed.output_tokens != isolated {
                return Err(format!(
                    "mixed batch mismatch: {:?} vs {isolated:?}",
                    mixed.output_tokens
                )
                .into());
            }
            println!("=== Mixed batch matches isolated requests ===");

            if !all_match {
                return Err("verification mismatch against reference fixture!".into());
            }
            println!("=== VERIFICATION PASSED (exact greedy token match) ===");
        }
        "generate" => {
            let tok = Tokenizer::from_file(args.model_dir.join("tokenizer.json"))
                .map_err(|e| format!("failed to load tokenizer.json: {e}"))?;
            let formatted = format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                args.prompt
            );
            let enc = tok
                .encode(formatted, false)
                .map_err(|e| format!("encode failed: {e}"))?;
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();

            let max_seqs = if args.max_seqs > 0 { args.max_seqs } else { 2 };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                prompt_ids.len() + args.max_tokens + 64
            };
            let mut engine = PipelineEngine::load(
                &args.model_dir,
                parallel,
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;
            let res = engine.generate_batch(&[prompt_ids], args.max_tokens, true)?;
            let text = tok
                .decode(&res.output_tokens[0], true)
                .map_err(|e| format!("decode failed: {e}"))?;
            println!("{text}");
            eprintln!(
                "[stats] out_tokens={} ttft={:.2}ms tpot={:.2}ms decode={:.2} tok/s e2e={:.2}s",
                res.output_tokens[0].len(),
                res.ttft_ms[0],
                res.tpot_ms[0],
                1000.0 / res.tpot_ms[0].max(1e-6),
                res.total_elapsed_s,
            );
        }
        "bench" | "pp-bench" | "ring-bench" | "ring-profile" | "boundary-bench" => {
            let max_c = *args.concurrencies.iter().max().unwrap_or(&1);
            let max_seqs = if args.max_seqs > 0 {
                args.max_seqs
            } else {
                max_c
            };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                args.input_len + args.output_len + 16
            };
            let mut engine = PipelineEngine::load(
                &args.model_dir,
                parallel.clone(),
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;

            // Build synthetic prompts of exact length `input_len` (diverse token IDs to avoid degenerate behavior).
            let make_prompts = |c: usize| -> Vec<Vec<u32>> {
                (0..c)
                    .map(|r| {
                        (0..args.input_len)
                            .map(|t| 1000 + ((r * 131 + t * 17) % 30000) as u32)
                            .collect()
                    })
                    .collect()
            };

            // Warmup cuBLAS/NCCL/kernels
            let warm = make_prompts(2.min(max_c));
            let _ = engine.generate_batch(&warm, 4, false)?;

            if args.mode == "boundary-bench" {
                let depth = parallel.pp_size;
                let mut modes = vec![
                    ("original", depth, false, "dma"),
                    ("async", depth, true, "dma"),
                ];
                match std::env::var("CHUG_SWEEP").as_deref().unwrap_or("all") {
                    "all" | "kernel" => {
                        modes.extend([
                            ("push", depth, true, "push"),
                            ("local", depth, true, "local"),
                            ("stream", depth, true, "stream"),
                        ]);
                        if std::env::var("CHUG_SWEEP").as_deref() != Ok("kernel") {
                            modes.extend([
                                ("deep_control", 2 * depth, false, "dma"),
                                ("deep", 2 * depth, true, "dma"),
                            ]);
                        }
                    }
                    "capacity" => modes.push(("deep", 2 * depth, true, "dma")),
                    "probe" => modes.truncate(1),
                    _ => return Err("CHUG_SWEEP must be all, kernel, capacity or probe".into()),
                }
                let configure =
                    |engine: &mut PipelineEngine, slots, ring, mode: &str| -> Result<(), String> {
                        engine.set_pipeline_schedule(slots, true)?;
                        engine.set_merge_pairs(false);
                        engine.set_io_ring(ring)?;
                        engine.set_boundary(mode)
                    };
                let diff = |a: &[Vec<u32>], b: &[Vec<u32>]| {
                    a.iter()
                        .flatten()
                        .zip(b.iter().flatten())
                        .filter(|(i, j)| i != j)
                        .count()
                };
                println!(
                    "tp,pp,requests,rep,mode,slots,rows,seconds,tok_s,median_ttft_ms,median_tpot_ms,median_e2e_ms,diff_original,diff_control"
                );
                for &c in &args.concurrencies {
                    let prompts = make_prompts(c);
                    let short = prompts.iter().map(|p| vec![p[0]]).collect::<Vec<_>>();
                    for &(_, slots, ring, mode) in &modes {
                        configure(&mut engine, slots, ring, mode)?;
                        engine.generate_batch(&short, 4, false)?;
                    }
                    for rep in 0..args.reps {
                        let mut results = std::collections::BTreeMap::new();
                        for &(name, slots, ring, mode) in &modes {
                            configure(&mut engine, slots, ring, mode)?;
                            let r = engine.generate_batch(&prompts, args.output_len, false)?;
                            if r.output_tokens.len() != c
                                || r.output_tokens.iter().any(|t| t.len() != args.output_len)
                            {
                                return Err("incomplete generation".into());
                            }
                            if rep == 0
                                && let Ok(dir) = std::env::var("CHUG_TOKEN_DIR")
                            {
                                let bytes: Vec<_> = r
                                    .output_tokens
                                    .iter()
                                    .flatten()
                                    .flat_map(|t| t.to_le_bytes())
                                    .collect();
                                std::fs::write(format!("{dir}/{c}-{name}.bin"), bytes)?;
                            }
                            results.insert(name, r);
                        }
                        for &(name, slots, _, _) in &modes {
                            let r = &results[name];
                            let original =
                                diff(&r.output_tokens, &results["original"].output_tokens);
                            let control = match name {
                                "stream" => Some("local"),
                                "push" => Some("async"),
                                "deep" if results.contains_key("deep_control") => {
                                    Some("deep_control")
                                }
                                "async" => Some("original"),
                                _ => None,
                            };
                            let delta =
                                control.map(|k| diff(&r.output_tokens, &results[k].output_tokens));
                            let change = delta.map(|n| n.to_string()).unwrap_or_default();
                            println!(
                                "{},{},{c},{rep},{name},{slots},{},{:.6},{:.3},{:.3},{:.3},{:.3},{original},{change}",
                                parallel.tp_size,
                                depth,
                                c.div_ceil(slots),
                                r.total_elapsed_s,
                                r.aggregate_output_tok_s,
                                median(&mut r.ttft_ms.clone()),
                                median(&mut r.tpot_ms.clone()),
                                median(&mut r.e2e_ms.clone())
                            );
                            if delta.is_some_and(|d| d != 0) {
                                return Err(
                                    format!("{name} mismatched its control at C={c}").into()
                                );
                            }
                        }
                        modes.reverse();
                    }
                }
                return Ok(());
            }
            if args.mode == "ring-profile" {
                // Capture one warmed burst. The optional collector is loaded
                // only via LD_PRELOAD so normal runs have no CUPTI dependency.
                let prompts = make_prompts(max_c);
                engine.generate_batch(&prompts, 5, false)?;
                let process = libloading::os::unix::Library::this();
                let activity =
                    unsafe { process.get::<unsafe extern "C" fn(i32)>(b"ring_activity\0")? };
                unsafe {
                    activity(1);
                }
                let result = engine.generate_batch(&prompts, args.output_len, false);
                unsafe {
                    activity(0);
                }
                println!("profiled {:.3} tokens/s", result?.aggregate_output_tok_s);
                return Ok(());
            }

            if args.mode == "ring-bench" {
                let mut modes = (parallel.pp_size..=engine.pipeline_capacity())
                    .flat_map(|slots| [(slots, false, false), (slots, true, false)])
                    .collect::<Vec<_>>();
                if engine.pipeline_capacity() == 2 * parallel.pp_size {
                    modes.push((engine.pipeline_capacity(), true, true));
                }
                println!(
                    "concurrency,rep,slots,ring,merge,e2e_s,output_tok_s,ttft_ms,tpot_ms,different_from_depth"
                );
                for &c in &args.concurrencies {
                    let prompts = make_prompts(c);
                    for &(slots, ring, merge) in &modes {
                        engine.set_pipeline_schedule(slots, true)?;
                        engine.set_io_ring(ring)?;
                        engine.set_merge_pairs(merge);
                        engine.generate_batch(&prompts, 5, false)?;
                    }
                    for rep in 0..args.reps {
                        let mut results = Vec::new();
                        for &(slots, ring, merge) in &modes {
                            engine.set_pipeline_schedule(slots, true)?;
                            engine.set_io_ring(ring)?;
                            engine.set_merge_pairs(merge);
                            let mut r = engine.generate_batch(&prompts, args.output_len, false)?;
                            let ttft = median(&mut r.ttft_ms);
                            let tpot = median(&mut r.tpot_ms);
                            results.push((slots, ring, r, ttft, tpot, merge));
                        }
                        let baseline = &results
                            .iter()
                            .find(|(s, ring, ..)| *s == parallel.pp_size && !ring)
                            .unwrap()
                            .2
                            .output_tokens;
                        for (slots, ring, r, ttft, tpot, merge) in &results {
                            let control = &results
                                .iter()
                                .find(|(s, on, ..)| s == slots && !on)
                                .unwrap()
                                .2
                                .output_tokens;
                            if !merge && *control != r.output_tokens {
                                return Err(format!("ring mismatch at c={c}, slots={slots}").into());
                            }
                            let diff = baseline
                                .iter()
                                .flatten()
                                .zip(r.output_tokens.iter().flatten())
                                .filter(|(a, b)| a != b)
                                .count();
                            println!(
                                "{c},{rep},{slots},{ring},{merge},{:.6},{:.3},{ttft:.3},{tpot:.3},{diff}",
                                r.total_elapsed_s, r.aggregate_output_tok_s
                            );
                        }
                        modes.reverse();
                    }
                }
                return Ok(());
            }

            if args.mode == "pp-bench" {
                // Same workers, tuning table, prompts and graph cache. Reverse
                // the order on alternate repetitions to reduce clock drift.
                let depth = parallel.pp_size;
                let mut modes = vec![(1, false), (depth, false), (depth, true)];
                if engine.pipeline_capacity() > depth {
                    modes.push((engine.pipeline_capacity(), true));
                }
                println!("concurrency,rep,slots,overlap,e2e_s,output_tok_s");
                for &c in &args.concurrencies {
                    let prompts = make_prompts(c);
                    for &(slots, overlap) in &modes {
                        engine.set_pipeline_schedule(slots, overlap)?;
                        engine.generate_batch(&prompts, args.output_len.min(4), false)?;
                    }
                    for rep in 0..args.reps {
                        let mut reference = None;
                        for &(slots, overlap) in &modes {
                            engine.set_pipeline_schedule(slots, overlap)?;
                            let result = engine.generate_batch(&prompts, args.output_len, false)?;
                            println!(
                                "{c},{rep},{slots},{overlap},{:.6},{:.3}",
                                result.total_elapsed_s, result.aggregate_output_tok_s
                            );
                            if slots == depth {
                                if let Some(tokens) = reference {
                                    if tokens != result.output_tokens {
                                        return Err(
                                            "split-stream output differs from same-stream output"
                                                .into(),
                                        );
                                    }
                                }
                                reference = Some(result.output_tokens);
                            }
                        }
                        modes.reverse();
                    }
                }
                return Ok(());
            }

            println!(
                "layout,input_tokens,output_tokens,concurrency,reps,median_e2e_s,median_ttft_ms,median_tpot_ms,median_decode_tok_s,median_agg_output_tok_s"
            );
            for &c in &args.concurrencies {
                let prompts = make_prompts(c);
                let mut e2es = Vec::with_capacity(args.reps);
                let mut ttfts = Vec::with_capacity(args.reps);
                let mut tpots = Vec::with_capacity(args.reps);
                let mut aggs = Vec::with_capacity(args.reps);

                for _ in 0..args.reps {
                    let res = engine.generate_batch(&prompts, args.output_len, false)?;
                    let mut r_ttft = res.ttft_ms.clone();
                    let mut r_tpot = res.tpot_ms.clone();
                    e2es.push(res.total_elapsed_s);
                    ttfts.push(median(&mut r_ttft));
                    tpots.push(median(&mut r_tpot));
                    aggs.push(res.aggregate_output_tok_s);
                }

                let med_e2e = median(&mut e2es);
                let med_ttft = median(&mut ttfts);
                let med_tpot = median(&mut tpots);
                let med_dec = if med_tpot > 0.0 {
                    1000.0 / med_tpot
                } else {
                    0.0
                };
                let med_agg = median(&mut aggs);
                println!(
                    "{},{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2}",
                    parallel,
                    args.input_len,
                    args.output_len,
                    c,
                    args.reps,
                    med_e2e,
                    med_ttft,
                    med_tpot,
                    med_dec,
                    med_agg,
                );
                let _ = std::io::Write::flush(&mut std::io::stdout());
            }
        }
        "prefill-bench" => {
            let max_len = *args.prefill_lengths.iter().max().unwrap_or(&128);
            let max_seqs = if args.max_seqs > 0 { args.max_seqs } else { 1 };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                max_len + 16
            };
            let mut engine = PipelineEngine::load(
                &args.model_dir,
                parallel.clone(),
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;

            // Warmup
            let _ = engine.generate_batch(&[vec![1000u32; 128]], 1, false)?;

            println!("layout,input_tokens,reps,median_e2e_s,effective_prefill_tok_s");
            for &len in &args.prefill_lengths {
                let prompt: Vec<u32> = (0..len).map(|t| 1000 + ((t * 17) % 30000) as u32).collect();
                let mut e2es = Vec::with_capacity(args.reps);
                for _ in 0..args.reps {
                    let res = engine.generate_batch(&[prompt.clone()], 1, false)?;
                    e2es.push(res.total_elapsed_s);
                }
                let med_e2e = median(&mut e2es);
                println!(
                    "{},{},{},{:.4},{:.2}",
                    parallel,
                    len,
                    args.reps,
                    med_e2e,
                    (len as f64) / med_e2e
                );
            }
        }
        "spec-bench" => {
            let max_seqs = if args.max_seqs > 0 { args.max_seqs } else { 2 };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                2048
            };
            let mut engine = PipelineEngine::load(
                &args.model_dir,
                parallel.clone(),
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;

            // 1. Speculative verification roofline: step latency vs verified token count k
            let roof_prompt: Vec<u32> = (0..128).map(|t| 1000 + ((t * 17) % 30000) as u32).collect();
            let k_values = [1usize, 2, 4, 8, 16, 32];
            let roof = engine.spec_verify_roofline(&roof_prompt, &k_values, 12)?;
            println!("=== Speculative C=1 Verification Roofline ({parallel}) ===");
            println!("k,step_ms,ms_per_tok_full_accept,tok_s_full_accept,overhead_vs_k1_pct");
            let base_ms = roof[0].1;
            for (k, ms) in &roof {
                let per_tok = ms / (*k as f64);
                let tok_s = 1000.0 / per_tok;
                let ovh = (ms / base_ms - 1.0) * 100.0;
                println!("{k},{ms:.2},{per_tok:.2},{tok_s:.2},{ovh:+.1}%");
            }

            // 2. Real end-to-end lossless prompt-lookup (n-gram) speculative decoding on a code-edit prompt
            let tok = Tokenizer::from_file(args.model_dir.join("tokenizer.json"))
                .map_err(|e| format!("tokenizer: {e}"))?;
            let code_prompt = "<|im_start|>user\nRefactor this Rust function to return Result<usize, String> instead of panicking, keeping the same variable names and structure:\n```rust\npub fn parse_stage_counts(spec: &str, pp_size: usize, total_layers: usize) -> Vec<usize> {\n    let counts: Vec<usize> = spec\n        .split(',')\n        .map(|s| s.trim().parse::<usize>().unwrap())\n        .collect();\n    assert_eq!(counts.len(), pp_size);\n    assert!(!counts.contains(&0));\n    let sum: usize = counts.iter().copied().sum();\n    assert_eq!(sum, total_layers);\n    counts\n}\n```\nOutput only the refactored Rust code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            let enc = tok
                .encode(code_prompt, false)
                .map_err(|e| format!("encode: {e}"))?;
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
            let out_len = args.output_len;

            // Warmup & baseline standard greedy decode
            let base_res = engine.generate_batch(&[prompt_ids.clone()], out_len, false)?;
            let base_toks = &base_res.output_tokens[0];
            let base_tpot = base_res.tpot_ms[0];
            let base_tok_s = 1000.0 / base_tpot.max(1e-6);

            // Lossless n-gram speculative decode (draft_k=8, ngram=3)
            let (spec_toks, steps, mean_acc, spec_s, spec_tok_s) =
                engine.generate_speculative_ngram(&prompt_ids, out_len, 8, 3)?;
            let exact_match = *base_toks == spec_toks;
            println!("=== End-to-End Lossless Prompt-Lookup Speculative PP ({parallel}, out={out_len}) ===");
            println!(
                "  exact_greedy_match={exact_match} | baseline={base_tok_s:.2} tok/s ({base_tpot:.2} ms/tok) | spec={spec_tok_s:.2} tok/s ({:.2} ms/tok) | speedup={:.2}x | steps={steps} | mean_accept={mean_acc:.2} tok/step (elapsed={spec_s:.3}s)",
                1000.0 / spec_tok_s.max(1e-6),
                spec_tok_s / base_tok_s.max(1e-6)
            );
            if !exact_match {
                return Err(format!(
                    "speculative mismatch! base={:?} spec={:?}",
                    &base_toks[..base_toks.len().min(16)],
                    &spec_toks[..spec_toks.len().min(16)]
                )
                .into());
            }
        }
        "pd-bench" => {
            let capacity = if args.max_seqs > 0 { args.max_seqs } else { 32 };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                2304
            };
            let mut engine = PipelineEngine::load(
                &args.model_dir,
                parallel.clone(),
                capacity,
                max_seq_len,
                args.max_batch_tokens,
            )?;

            // Warmup decode & prefill shapes
            let _ = engine.generate_batch(&[vec![1000u32; 128]], 2, false)?;

            // Realistic heterogeneous mixed P/D workload: 64 requests, prompts 128..2048, outputs 48..192
            let prompt_lens = [128usize, 512, 1024, 2048, 256, 1536, 512, 1024];
            let out_lens = [64usize, 128, 96, 64, 160, 96, 128, 192];
            let n_total = 64usize;
            let (tx, rx) = std::sync::mpsc::channel::<chug::engine::pipeline::live::Request>();
            let mut receivers = Vec::with_capacity(n_total);
            let mut submit_times = Vec::with_capacity(n_total);

            let t_wall = std::time::Instant::now();
            let producer = std::thread::spawn(move || {
                let mut rxs = Vec::with_capacity(n_total);
                let mut subs = Vec::with_capacity(n_total);
                for i in 0..n_total {
                    let plen = prompt_lens[i % prompt_lens.len()];
                    let olen = out_lens[i % out_lens.len()];
                    let prompt: Vec<u32> = (0..plen)
                        .map(|t| 1000 + (((i * 131 + t * 17) % 30000) as u32))
                        .collect();
                    let (rtx, rrx) = std::sync::mpsc::channel();
                    let sub = std::time::Instant::now();
                    let _ = tx.send(chug::engine::pipeline::live::Request {
                        prompt,
                        limit: olen,
                        stop_on_eos: false,
                        reply: rtx,
                    });
                    rxs.push((olen, rrx));
                    subs.push(sub);
                    // Stagger arrivals slightly after initial burst so long prefills arrive mid-decode
                    if i >= capacity / 2 {
                        std::thread::sleep(std::time::Duration::from_millis(60));
                    }
                }
                (rxs, subs)
            });

            let stats = engine.serve(rx, capacity, true)?;
            let elapsed_s = t_wall.elapsed().as_secs_f64();
            let (rxs, subs) = producer.join().map_err(|_| "producer panicked")?;
            receivers.extend(rxs);
            submit_times.extend(subs);

            let mut ttfts = Vec::with_capacity(n_total);
            let mut itls = Vec::new();
            let mut total_out = 0usize;
            let mut total_in = 0usize;
            for (i, ((_, rrx), sub)) in receivers.into_iter().zip(submit_times).enumerate() {
                total_in += prompt_lens[i % prompt_lens.len()];
                let mut prev = None;
                while let Ok(Ok(tok)) = rrx.recv() {
                    total_out += 1;
                    if let Some(p) = prev {
                        itls.push(tok.at.duration_since(p).as_secs_f64() * 1000.0);
                    } else {
                        ttfts.push(tok.at.duration_since(sub).as_secs_f64() * 1000.0);
                    }
                    prev = Some(tok.at);
                }
            }
            let pct = |v: &mut Vec<f64>, p: f64| -> f64 {
                if v.is_empty() {
                    return 0.0;
                }
                v.sort_by(|a, b| a.total_cmp(b));
                let idx = ((v.len() - 1) as f64 * p).round() as usize;
                v[idx.min(v.len() - 1)]
            };
            let ttft_p50 = pct(&mut ttfts, 0.50);
            let ttft_p95 = pct(&mut ttfts, 0.95);
            let itl_p50 = pct(&mut itls, 0.50);
            let itl_p95 = pct(&mut itls, 0.95);
            let itl_p99 = pct(&mut itls, 0.99);
            println!(
                "layout,elapsed_s,out_tok_s,total_tok_s,ttft_p50_ms,ttft_p95_ms,itl_p50_ms,itl_p95_ms,itl_p99_ms,prefill_steps,decode_steps"
            );
            println!(
                "{},{:.3},{:.2},{:.2},{:.1},{:.1},{:.2},{:.2},{:.2},{},{}",
                parallel,
                elapsed_s,
                total_out as f64 / elapsed_s,
                (total_in + total_out) as f64 / elapsed_s,
                ttft_p50,
                ttft_p95,
                itl_p50,
                itl_p95,
                itl_p99,
                stats.prefill_steps,
                stats.decode_steps
            );
        }
        "draft-spec-bench" => {
            let max_seqs = if args.max_seqs > 0 { args.max_seqs } else { 16 };
            let max_seq_len = if args.max_seq_len > 0 {
                args.max_seq_len
            } else {
                1024
            };
            let mut target = PipelineEngine::load(
                &args.model_dir,
                parallel.clone(),
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;
            let draft_parallel = ParallelConfig::new(1, 1, vec![args.devices[0]])?;
            let mut draft = PipelineEngine::load(
                &args.draft_model_dir,
                draft_parallel,
                max_seqs,
                max_seq_len,
                args.max_batch_tokens,
            )?;

            let tok = Tokenizer::from_file(args.model_dir.join("tokenizer.json"))
                .map_err(|e| format!("tokenizer: {e}"))?;

            let prompts: [(&str, &str); 4] = [
                (
                    "math",
                    "<|im_start|>user\nSolve step by step: A train leaves station A at 60 km/h and another leaves station B 300 km away at 90 km/h 30 minutes later. When and where do they meet?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                ),
                (
                    "code",
                    "<|im_start|>user\nWrite a clean, well-documented Python implementation of an LRU cache with O(1) get and put using a doubly linked list and hash map.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                ),
                (
                    "systems",
                    "<|im_start|>user\nExplain how virtual memory page tables, TLBs, and copy-on-write fork() interact in Linux, and why huge pages help database workloads.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                ),
                (
                    "prose",
                    "<|im_start|>user\nWrite the opening paragraphs of a sci-fi short story set on a tidally locked ocean planet where the first deep-sea relay station loses contact with orbit.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                ),
            ];

            let out_len = args.output_len;
            // Warmup graphs for both draft and target
            let warm_ids: Vec<u32> = tok.encode(prompts[0].1, false).unwrap().get_ids().to_vec();
            let _ = target.generate_batch(&[warm_ids.clone()], 4, false)?;
            let _ = draft.generate_batch(&[warm_ids.clone()], 4, false)?;
            for k in [1usize, 2, 3, 4, 5, 6, 8, 9] {
                let dummy = vec![warm_ids[0]; k];
                for _ in 0..2 {
                    let _ = target.spec_verify_step(&dummy, warm_ids.len() as u32)?;
                    let _ = draft.spec_verify_step(&dummy, warm_ids.len() as u32)?;
                }
            }

            println!("task,mode,k,exact_match,mean_accept,tok_s,speedup,detail");
            for (name, text) in &prompts {
                let ids: Vec<u32> = tok
                    .encode(*text, false)
                    .map_err(|e| format!("encode {name}: {e}"))?
                    .get_ids()
                    .to_vec();

                let base = target.generate_batch(&[ids.clone()], out_len, false)?;
                let base_toks = &base.output_tokens[0];
                let base_tok_s = 1000.0 / base.tpot_ms[0].max(1e-6);
                println!(
                    "{name},baseline,0,true,1.00,{base_tok_s:.2},1.00x,tpot={:.2}ms",
                    base.tpot_ms[0]
                );

                for &k in &[3usize, 5, 8] {
                    let (spec_toks, steps, acc, ds, vs, tot, toks) =
                        target.generate_speculative_draft(&mut draft, &ids, out_len, k)?;
                    let exact = *base_toks == spec_toks;
                    let match_prefix = base_toks
                        .iter()
                        .zip(&spec_toks)
                        .take_while(|(a, b)| a == b)
                        .count();
                    println!(
                        "{name},draft_verify,{k},{exact},{acc:.2},{toks:.2},{:.2}x,steps={steps} draft={:.2}s verify={:.2}s tot={:.2}s prefix={match_prefix}/{out_len}",
                        toks / base_tok_s.max(1e-6),
                        ds,
                        vs,
                        tot
                    );
                }

                if parallel.pp_size >= 2 {
                    for &k in &[2usize, 3, 4] {
                        let (spec_toks, waves, hits, launched, acc, tot, toks) =
                            target.generate_speculative_pipelined(&mut draft, &ids, out_len, k)?;
                        let exact = *base_toks == spec_toks;
                        let match_prefix = base_toks
                            .iter()
                            .zip(&spec_toks)
                            .take_while(|(a, b)| a == b)
                            .count();
                        println!(
                            "{name},pipelined_pp,{k},{exact},{acc:.2},{toks:.2},{:.2}x,waves={waves} w2_hits={hits}/{launched} tot={:.2}s prefix={match_prefix}/{out_len}",
                            toks / base_tok_s.max(1e-6),
                            tot
                        );
                    }
                }
            }
        }
        other => {
            return Err(format!("unknown mode '{other}'\n{}", usage()).into());
        }
    }

    Ok(())
}
