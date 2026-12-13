# TP2+PP2 transfer comparison

Qwen3-32B BF16 on four RTX A4500s on bly. Ranks 0–1 and 2–3 form the two TP
groups. All three configurations use two pipeline stages. The original
schedule copies activations on the producer's compute stream. The split
schedule uses a dedicated CUDA stream per sender. Both have two slots.
This is a schedule comparison within the current Rust build.

Each point uses one warmup and three timed bursts of identical synthetic
token IDs. During decode, the numerator counts all output tokens and the
denominator includes prefill. The single-request prefill probe counts input
tokens and measures through the first output token. Rust alternates schedule
order between trials and checks exact output IDs across the pair. vLLM 0.33.0
uses concurrent non-streaming localhost HTTP requests with greedy sampling
and prefix caching off. The client checks token counts. Rust is in process.
There is no cross-engine token parity test here.

The Rust decode run allocated 240 sequences × 256 tokens. At C=240 the
accumulated graph cache exhausted memory during capture, so the C=240 pair
was measured in a fresh process. The vLLM short-context setup used 0.95
utilization, 240 sequences, 1024 batched tokens, 256 context, and graph memory
estimation disabled. Both vLLM launches reported 43,232 KV tokens. A client
disconnect after C=160 prompted a fresh server and fresh HTTP connections
per request for C=192–240. Earlier requests used connection pooling.
Prefill used 9216 context, 96 sequences, 2048 batched tokens and 0.88
utilization. The smaller Rust prefill allocation holds one sequence.

## Reproduce

Build the paired binary with the same cargo oxide command as in bly.sh,
substituting `--bin paired` for `--bin chug`. Place the binary, libchug_cuda.so,
run.sh, serve_bench.py and a Python 3.12 venv named venv with vLLM 0.33.0
in a dedicated directory. Set MODEL to the staged model and CHUG_LIBS to
the directory with the CUDA 13 cuBLAS and NCCL libraries. Run each job
separately with all four GPUs free, waiting for the previous job to exit.

```sh
bash run.sh prefill rust >rust-prefill.csv
POINTS=1,16,32,48,64,80,96,112,128,160,192,224 bash run.sh decode rust >rust-decode.csv
POINTS=240 bash run.sh decode rust >last.csv
tail -n+2 last.csv >>rust-decode.csv
bash run.sh decode vllm >vllm-decode.csv
bash run.sh prefill vllm >vllm-prefill.csv
python3 summarize.py . >summary.csv
python3 plot.py summary.csv >comparison.html
```

The checked-in client uses fresh connections throughout to avoid the observed
disconnect. The raw CSVs preserve the measured trials. The preemption column
is the change in the vLLM counter per burst. Treat sub-percent differences
with caution given three trials, thermal drift and differing serving paths.
