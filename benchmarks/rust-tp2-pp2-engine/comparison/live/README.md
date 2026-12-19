# Iteration scheduling, TP2 reductions and split-process PP2

Build from the benchmark crate with `bash bly.sh build`. Copy the resulting
chug and live, libchug_cuda.so and these two shell scripts to a scratch
directory with the model at MODEL. Set LD_LIBRARY_PATH to include that
directory and the usual CUDA libraries.
Run `bash run.sh` and then `bash net.sh` on four idle
GPUs. Run `python3 summarize.py && python3 plot.py` alongside the resulting CSV files.
The scripts use Qwen3-32B BF16, greedy generation, TP2+PP2, 512-row
chunks and two pipeline slots. Reported rates count generated tokens per
second including prompt processing. No HTTP or tokenization is timed.

## Iteration-level scheduling

PipelineEngine::serve reads a channel of requests and streams token IDs
and timestamps to their reply channels. It assigns physical KV rows from
a free list. Each request has an independent length and optional EOS
stopping. A row returns to the pool only after both TP ranks finish the
step. Ready requests are spread over idle slots. Prompt chunks and decode
use separate turns to preserve optimized attention and graph replay.
This is a fixed allocation of contiguous KV rows, without paging.

The control admits another cohort only when all requests from the previous
group finish. It retires completed rows immediately and does no padding.
Both arms use the same scheduling code and input order. For 48 requests
and 16 KV rows, uniform uses 64 prompt and 16 generated tokens each.
Mixed repeats input lengths 32/64/96/64 and output lengths 4/4/4/32.
Staggered has the mixed lengths and releases eight requests every 220 ms.
Latency and time to first token include waiting from scheduled arrival.
Each trial reports percentiles across the 48 requests. The summary takes
the median of three trials and counts differences at corresponding greedy
token positions. Request lengths are fixed, with EOS stopping disabled.
A separate test compares six small requests on two reusable KV rows
against isolated generation.

## TP2

CHUG_BOUNDARY=layer-stream selects the experimental kernel on both the
attention output and MLP down projections throughout the transformer.
Each rank launches a full matrix multiply. The second block to complete
a tile performs both residual sums and communicates them to both GPUs.
It uses native system-scope peer atomics and a post-projection rank fence.
RMSNorm needs an entire row, so it remains a separate kernel. The FP32
sums use the gate-up workspace after SwiGLU or before the next gate-up
operation. Stage-final residuals are written directly in BF16. The local
control uses the same custom GEMM with the original separate TP reduction.
The baseline uses cuBLASLt and the original peer reduction. Prompts have
128 tokens and each request generates 32. Schedule order reverses between
trials. All three modes share resident weights and tuning.

## TCP transport

Two processes own GPUs 0–1 and 2–3 respectively. Only the local stage
loads in each process. One TCP connection per rank carries metadata,
BF16 activations and the return samples. The sender enqueues D2H into
pinned memory and waits per tile on a separate thread. The receiver
uploads tiles as they arrive. For prefill, CUDA events release row ranges
after each final TP residual kernel, following one whole down projection.
The next stage consumes the completed activation. It does not start its
attention kernels on partial rows. Decode retains its CUDA graph.

The test uses 32 requests of 128 input and 16 output tokens. It checks
the arithmetic fixture and compares every tile schedule with the same
processes' unpaced whole-buffer output. Order rotates each trial.
The launch script binds only loopback. Separate hosts would need a
trusted private link or authenticated tunnel. This experimental protocol
has no built-in authentication, encryption or failure recovery.

The unpaced result measures actual TCP loopback on one host. Other rows
simulate a shared 10 Gbit/s or 1 Gbit/s activation link by assigning half
the payload budget to each rank. The sender uses cumulative deadlines
within each message starting at first tile readiness, adding 100 or 500
microseconds once per message. The pacing excludes metadata and samples.
Native socket overhead remains. There is no simulation of packet loss,
RDMA, external contention or actual switch behavior.

## Findings on four RTX A4500 GPUs

The scheduler helped most when a few long requests held up a group.
For staggered arrivals, mean rows per decode step rose from 1.94 to 5.65,
throughput from 62.2 to 127.5 tokens/s, and p95 first token time fell
from 5.57 to 1.08 seconds. With mixed lengths available immediately,
throughput rose 60.8%. Uniform lengths gained only 1.2%. These comparisons
use the cohort scheduler in this engine as the control. They do not
measure a gain over vLLM or a change in hardware utilization.

On synthetic inputs the changed schedules differed at 26 of 528 generated
positions for mixed lengths and 50 of 528 for staggered arrivals. One
early greedy choice can change many later tokens. The separate check
mode holds admission at 16 and runs continuous batching twice. In
`reuse.csv`, refill=false assigns 48 distinct rows and refill=true
recycles 16. The last column compares those two runs. Both workloads matched exactly across the two allocations.

At 96 requests cuBLASLt achieved 558.7 tokens/s. The custom GEMM reached
386.6 with a separate reduction and 379.9 with fusion. At 16 requests the
two custom modes differed by less than 0.2%. Both custom modes agreed
exactly with each other and differed from cuBLASLt at 80/512 positions
at concurrency 16 and 323/3072 at 96. The fused kernel passed the
arithmetic and mixed-batch fixtures in [verify.txt](verify.txt). These
checks do not establish general model quality.

All 27 TCP runs matched the unpaced whole-buffer output exactly. At the
simulated 1 Gbit/s setting, 16-row transfers raised throughput from
204.0 to 205.2 tokens/s and reduced median first-token time by 7.3 ms.
At 10 Gbit/s the gain was 0.45%. Unpaced loopback varied substantially
between trials, especially for 16-row transfers. See the min and max
columns in [tcp-summary.csv](tcp-summary.csv). These runs show little
throughput benefit from overlapping copies while still waiting for all
rows before starting downstream compute. They do not test downstream
compute on partial activations.
