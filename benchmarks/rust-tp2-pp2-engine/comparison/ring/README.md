# Overlapping input, stage execution, peer transfer and output

This experiment changes the I/O schedule in the original Rust pipeline.
Each GPU retains one compute stream and its existing cuBLASLt tuning,
tensor-parallel kernels, graph replay, weights and KV cache.

In the four-slot case, stage 1 can upload A as it starts computing B.
The peer transfer stream can send C to stage 2 while stage 2 computes D.
After stage 2 samples, a separate stream downloads its local top scores
and token IDs. A completion thread waits on the download event and sends
those results to the coordinator. The compute thread can queue another
step immediately. Both TP ranks must return before a slot is reused.

The input is token IDs, positions and sequence IDs (12 bytes per row).
Weights and KV remain on device. A peer copy carries a full BF16 hidden
row (10,240 bytes per row here). Each last-stage GPU downloads 8 bytes
per sampled row. This experiment targets DMA between devices and the
host. It leaves memory accesses inside the model kernels unchanged.

## Controls

- Default uses two slots with a separate peer copy stream, in-stream
  input and synchronous output.
- Set CHUG_PP_RING=1 for per-slot device I/O buffers, pinned host storage,
  independent input and output streams, and asynchronous completion.
  CHUG_PP_SLOTS=4 allocates four slots. The ingress stream waits for the
  prior batch to reach its compute stream before staging one batch ahead.
- CHUG_PP_MERGE=1 joins adjacent pairs at the transition from prefill
  to decode, once both slots are free. Sequence IDs retain KV ownership.
  An unpaired slot continues on its own. The toggle is independent of I/O.
- ring-bench keeps the weights and tuning resident, warms each schedule,
  reverses schedule order between trials and checks exact token equality
  against the same number of slots without async I/O. Counts relative to
  two slots include all subsequent differences after a greedy divergence.
  The merged variant reports differences relative to two slots separately.
  The timing includes prefill and sampling. Throughput counts output only.

## Reproduction

Build chug with bash bly.sh build. Build the optional activity collector
inside the same CUDA 13.2 builder from the crate directory.

```sh
g++ -O2 -shared -fPIC -I/usr/local/cuda/include comparison/ring/activity.cpp \
    -L/usr/local/cuda/lib64 -lcupti -o activity.so
```

Use a scratch directory containing chug, activity.so and run.sh. Put
libcupti.so.13 and the usual engine dependencies on LD_LIBRARY_PATH.
Set MODEL to the Qwen3-32B directory. Run on four idle GPUs.

```sh
bash run.sh verify
bash run.sh profile
bash run.sh bench
```

Copy the compressed traces and paired.csv beside analyze.py and plot.py,
then run python3 analyze.py and python3 plot.py. The trace files contain
one line per kernel or DMA operation, with kind, GPU, stream, start and
end in nanoseconds, bytes and destination GPU. copy1 and copy2 are H2D
and D2H. The collector fails on dropped records. Profiling runs separately
from the throughput experiment.

## Interpreting the trace

Mode 0 is the two-slot control. Modes 2 and 4 use async I/O. Measurements
use 96 requests and 128 input tokens. For each link, identify decode
transfers by byte count and exclude the first and last two iterations.
Kernel-active time is the union of concurrent kernel intervals, including
TP synchronization kernels. It measures neither SM occupancy nor achieved
memory bandwidth. The peer overlap percentages divide intersection time
by peer copy time. Four-way time intersects a sender H2D operation,
a sender kernel, peer DMA and a receiver kernel on that GPU pair.
The trace has no request IDs. It measures simultaneous operations and
cannot establish batch identity by itself. Very short intersections are
sensitive to timestamp precision and instrumentation overhead.

For prefill, the trace analysis keeps the middle 10 of the 12 full
1,024-row transfers, beginning at the second transfer and ending at the
start of the last. Each phase is measured independently. The visualization
selects the transfer with the most four-way overlap for each phase and
mode, or the first transfer if all are tied. The percentages use the
whole trimmed interval. A blank row means no activity in the selected
window.

For the 33/31 layer follow-up, copy the chug binary to shift and run
bash shift.sh. CHUG_PP_LAYERS accepts comma-separated counts summing to
the model depth. This changes the split between full layers. The new
process tunes GEMMs again, so differences between splits can include
tuning and clock variation. The activity summary labels these traces
shift2 and shift4. Reproduce prefill-only timing with the same settings
as the paired run, using 96 requests and --output-len 1. Multiply that
output rate by 128 for prompt tokens per second including first sampling.

## Results on bly

With 32 layers per stage the four-slot trace showed all four types of
activity together during 8 of the 10 interior prefill copies per GPU
pair. Both GPUs ran kernels during about 72% of the peer transfer time,
and the transfers occupied 0.84% of that prefill window. The unprofiled
prefill-only rate moved from 3,667 to 3,684 prompt tokens/s.

At 96 requests the two-slot engine decoded groups of 48 rows and the
four-slot engine decoded groups of 24. Four smaller steps per generation
round cost more than two larger ones. Merging pairs restored throughput
to within 1% of the original at both 96 and 192 requests. Across the
paired trials, asynchronous I/O preserved greedy IDs at fixed slot count.
At 192 requests, three and four slots differed from two slots at 505
of 6,144 positions. The merged path matched two-slot outputs.

Moving one layer to the first stage shifted the bottleneck. The four-slot
33/31 trace reached 99.94% concurrent kernel time on each GPU pair in
steady decode, while prefill fell to 92.6%. For decode, about 97% of
peer DMA coincided with kernels on both ends. Input was so short that
only 2 to 4 of 76 interior peer transfers intersected all four activities
on each link. Busy time alone is a poor proxy for tokens per second.
The four-slot shifted throughput file comes from a separate bench run
and has no same-process token comparison. The shifted layout passed
the single, batched and mixed reference checks.
