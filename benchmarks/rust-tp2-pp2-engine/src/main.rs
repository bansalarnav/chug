// CLI and benchmark entrypoint for `chug`, a Rust/CUDA TP+PP inference engine.

use std::error::Error;
use std::path::PathBuf;

use chug::distributed::topology::ParallelConfig;
use chug::engine::pipeline::PipelineEngine;
use tokenizers::Tokenizer;

struct CliArgs {
    mode: String,
    model_dir: PathBuf,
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
    "Usage: chug <generate|verify|bench|prefill-bench> [options]\n\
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
            println!("=== Verify C=4 (2-microbatch ping-pong) ===");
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
        "bench" => {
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
        other => {
            return Err(format!("unknown mode '{other}'\n{}", usage()).into());
        }
    }

    Ok(())
}
