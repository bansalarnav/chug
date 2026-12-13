# Concurrent PP batches and tiled TP reductions

All measurements use Qwen3-32B BF16 on four RTX A4500s on bly. All variants
run in process with greedy generation. Throughput includes prefill. Rows
labelled tp2 and tp4 use prompt tokens per second through one output token.
Other rows report aggregate output tokens per second. Each mode uses one
warmup, three trials and alternating schedule order. Each comparison shares
resident weights and the same cuBLASLt tuning table.

## Pipeline experiment

- **original** uses two static microbatches and one compute stream per GPU.
  Stage 1 can compute A while stage 0 computes B. A stage sends its output
  on the same stream that produced it.
- **split** sends the same outputs on a separate CUDA stream. The next slot
  can start on the sender before the transfer finishes.
- **dual** runs two independent batches, each with one slot per stage and a
  separate transfer stream. Two workers per GPU can schedule different work
  simultaneously. Only weights, device contexts and tuning are shared.
  The two lanes own separate KV arenas, scratch, graph caches, TP flags,
  peer pointers, cuBLAS handles and workspaces. For comparison, the main
  lane retains capacity for the whole burst, and the second lane allocates
  half that much again. A deployed pair can size each to its own load.
- **dual_pp** runs the two lanes with two pipeline slots each. It checks
  outputs against sequential execution of the same halves with two slots
  each. This changes GEMM sizes relative to original, and output differences
  from original are counted separately.
- **balanced** uses one two-slot pipeline with split transfers. It assigns
  longest prompts first to the least loaded slot with room. It preserves
  request IDs and the number of requests per slot. After assignment, the
  final version serves shorter prompts first within each slot. Use
  `CHUG_BALANCE_PREFILL=1` or `set_balance_prefill(true)` to opt in.

With two independent sets of spinning peer barriers we observed stalls.
The concurrent TP2 path exchanges recorded events between peer workers and
enqueues cross-device stream waits in both lanes. That prevents spinning
kernels on opposite devices waiting for different batches. The exchange
must run at every step, so this path disables graph replay. The normal
single-lane baseline still uses graphs. Timings include this cost and the
second coordinator thread. The test uses fixed bursts, without dynamic
admission of new requests.

The mixed workload starts with 16 prompts of 128 tokens followed by 16 of
512 tokens. The order test uses these same prompts grouped, alternating,
and in a deterministic shuffle. It compares split transfers with and
without balancing. Short and long TTFT are the medians of the per-trial
mean time to first token for each group. The earlier mixed.csv balanced
row and longfirst.csv used longest-first service as well as longest-first
assignment. The final order.csv uses shortest-first service. Re-running
mixed with the final binary uses shortest-first service as well.
The order control keeps split transfers enabled in both modes.

The separate timing trace records GPU events on both compute streams
relative to a shared per-device event. It includes warmup and one timed
16-output mixed burst. Overlap is intersection divided by union of stage
compute intervals on one GPU. This includes stalls and does not measure
memory bandwidth, SM occupancy or simultaneous execution of instructions.
The interactive timeline uses the timed portion only, rebased on each
GPU's first measured compute event. The timing.csv aggregate includes
warmup. The trace was collected separately from throughput measurements.

## Tensor parallel experiment

Split the attention output and MLP down projections along rows. Each tile
has all hidden columns. After a tile GEMM completes, the reduction stream
waits on its event, then runs the TP2 peer sum plus residual and RMSNorm,
or TP4 NCCL all-reduce. The compute stream advances to the next tile and
rejoins before consuming the result. TP2 leaves the final unnormalized
down projection and graph-captured decode unchanged. TP4 uses the existing
small-batch path at 16 rows or below. The serialized control uses the same
tile boundaries and kernels on one stream.

This uses multiple cuBLASLt calls, not a custom GEMM epilogue. The row
split can reread weights, add kernel launches and change floating-point
reduction order. Serial and concurrent tile results are checked for exact
agreement. Differences from untiled greedy outputs are token positions,
including any divergence following the first changed token. These tests
do not establish model quality equivalence.

## Reproduce

Run `bash bly.sh build` in the benchmark crate. Use the resulting overlap
binary with the usual CUDA and NCCL libraries and libchug_cuda.so on
LD_LIBRARY_PATH. Set MODEL to the model directory and CUDA_DEVICE_ORDER
to PCI_BUS_ID. Leave other CHUG options unset.

```sh
./overlap "$MODEL" pp 16,96,128 128 3 >pp.csv
./overlap "$MODEL" mixed 32 64 3 >mixed.csv
./overlap "$MODEL" order 32 64 3 >order.csv
CHUG_LANE_TRACE=1 ./overlap "$MODEL" mixed 32 16 1 2>trace.log
python3 trace.py <trace.log >timing.csv
./overlap "$MODEL" tp2 2048,8192 1 3 >tp2.csv
./overlap "$MODEL" tp4 2048,8192 1 3 >tp4.csv
./overlap "$MODEL" tp4-decode 128 32 3 >decode.csv
./overlap "$MODEL" tp4-only 128 32 3 >only.csv
python3 summary.py >summary.csv
```

TP2 prefill uses 256-row tiles within 512-token chunks, TP4 prefill uses
512-row tiles within 1024-token chunks. The two TP4 generation probes use
64-row tiles throughout the burst and during decode alone, respectively.
Keep the latter two modes experimental because their generated IDs differ
from untiled execution.
