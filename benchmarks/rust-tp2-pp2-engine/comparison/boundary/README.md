# PP4 and TP2+PP2 boundary benchmark

Four RTX A4500 GPUs, Qwen3-32B BF16, greedy generation in process. PP4
uses one GPU per stage with 16 layers each. TP2+PP2 has 32 layers per
stage and NVLink within each pair. Devices are in PCI bus order. PP4
crosses NVLink, PCIe, then NVLink. The model and KV stay in GPU memory.

## What changes

* **original** uses one slot per stage, the existing separate peer DMA
  stream, in-stream input and synchronous output.
* **async** enables pinned I/O, slot-local buffers and completion threads
  at the same depth. **deep** doubles the slots with async I/O. The
  **deep_control** uses twice the original slots with original I/O.
* **push** keeps cuBLASLt and writes the residual addition straight to
  the peer slot. With TP2 it also sums both partials after a rank barrier.
* **local** replaces only the final down projection of each sending
  stage with one custom full-batch GEMM. The normal residual and peer
  copy follow. **stream** uses the same GEMM math and sends completed
  tiles directly from the epilogue. Both use async I/O. Graph keys
  include the schedule so replay cannot reuse an old destination.
* The native SM86 kernel uses 64×64 CTAs, pipelined asynchronous shared
  memory loads and BF16 tensor cores with FP32 accumulators. For TP1
  at 128+ rows the benchmark build uses CUTLASS 128×128 tiles. For
  TP2, the second CTA to publish a partial tile uses a system-scope
  atomic to take responsibility for both ranks' reductions, residuals
  and downstream stores. No block spins waiting for its partner. A rank
  rendezvous protects completion and reuse. Native peer atomics and
  full peer access are required. The downstream stage waits for the
  complete activation before running its original full-batch kernels.
  These experiments do not change attention or overlap every internal
  TP collective. A single grid still reads weights across multiple CTAs.

## Reproduction

From the Rust benchmark crate, install the optional headers and build.

```sh
uv pip install --no-deps --target .dist/cutlass nvidia-cutlass==3.8.0.0
bash bly.sh build
```

Without these headers the native 64×64 kernel handles all sizes.
Copy chug, libchug_cuda.so, check.py, link.py and run.sh to a temporary
directory. On four free GPUs set MODEL, CUDA_DEVICE_ORDER=PCI_BUS_ID,
and LD_LIBRARY_PATH including the directory and CUDA libraries. Run
python3 check.py for exact CPU reference checks, python3 link.py for
the per-link timer, then bash run.sh kernel, bash run.sh capacity and
bash run.sh ppcap. The standalone timer uses CUDA events, eight calls
per measurement, one warmup and five measurements with reversed order.
The dma case serializes the local fused GEMM and copy on one stream.
link.csv uses native tiles and wide-link.csv includes the wider variant.
The timer does not model pipeline contention.

The end-to-end tests use 128 prompt and 32 generated tokens per request,
with a 160-position KV reservation. Each trial counts output tokens
divided by full burst wall time, including prefill. Latency is the
median time from burst submission to each request's final token. TTFT
and TPOT also include scheduling waits. Each shape is warmed on short
prompts before timing. Orders reverse between trials. Comparisons
within a process share loaded weights and a cuBLASLt tuning table.
The kernel sweep uses up to 1,024 tokens per chunk, capacity runs use
512 unless specified. Compare within the same run to control for this.

Run python3 analyze.py next to the raw CSVs and first-trial token folders.
Token files contain request-major little-endian u32 IDs. Each within-run
difference counts positions against original, including the suffix after
any divergence. Matched controls are tested for exact equality on every
trial. The fixed-row test compares the common prompt prefix of the two
bursts. Different greedy trajectories do not establish quality equivalence.

## Capacity and caveats

The initial cap2 process reserved C384 but exhausted memory during
graph capture after finishing C192. Its error string originally named
cuMemcpyPeerAsync for every CUDA error. The failing call was graph
instantiation. The error label now reports a generic driver error.
cap2.csv retains the completed smaller points. The primary sweep small2
used a C352 reservation and this command.

```sh
bash run.sh custom small2 2 capacity 96,128,160,192,256,320,352 352 512 3
bash limits.sh
```

CHUG_GRAPH_SHAPES=3 limits the graph cache per worker to three recent
combinations of row count, async I/O and boundary mode. It keeps all
slot addresses for the same combination. Zero or unset keeps the old
unbounded behavior. The limit is used by limits.sh. The first cold
C384 attempt stalled in initial warmup with one GPU busy. The process
was stopped. The retry completed all three C384 trials before switching
to C192. No timed trial was taken from the stalled attempt. This does
not establish long-running stability at the memory limit.

only384 starts with a clean cache. It is a separate process from small2.
The fixed-row comparison for 96 rows uses only384 for both points. PP4
uses cap4 for the even split. balanced320 changes the layer counts to
15/17/17/15 to leave more memory on the embedding and LM head GPUs.
The KV budget is proportional to requests × positions × local layers ×
local KV heads. Additional pipeline slots allocate additional activation
buffers. They do not increase the KV capacity. Peak rates here are the
largest observed medians on a finite grid of fixed bursts. They do not
measure continuous serving, sustained arrival rate or maximum context.
