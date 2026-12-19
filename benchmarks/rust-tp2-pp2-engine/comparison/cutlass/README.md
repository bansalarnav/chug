# CUTLASS projection and TP2 communication

This opt-in experiment replaces the attention output and MLP down
projections on both stages of TP2+PP2. The other projections still use
the original engine. The default path is unchanged.

## What runs

The SM86 build uses CUTLASS 3.8 BF16 tensor-core GEMMs with FP32
accumulation. The output iterator in `cuda/tp_cutlass.cuh` reuses the
stock tile predicates and stores each rounded vector from registers.
With mirroring enabled it issues a second store to the sibling's
receiving buffer. This avoids a separate copy kernel and global reload.
Each rank continues to run its original post-GEMM fence. Both inputs
to the subsequent residual sum and RMSNorm are now local. The arithmetic
reduction is still separate. Two receiving buffers alternate between
attention and MLP so the intervening fence protects reuse. Together they
add 10 MiB per GPU at 512 rows and 5120 hidden units.

The isolated sweep runs on GPUs 0 and 1 of bly. GPU 0 computes and
optionally writes to GPU 1 over NVLink. `configs.csv` enumerates 20
block/warp layouts, 2 pipeline depths and 5 threadblock swizzle widths.
These are 200 configurations from 40 compiled kernels. Different
swizzles can schedule equivalent work, especially at small row counts.
Each trial tests 18 matrix shapes with 1 warmup and 6 timed launches per
configuration and destination. The cuBLASLt number is the fastest
successful plan among up to 16 heuristics with a 32 MiB workspace limit.
The sweep checks both local and remote destinations against independent
FP32 dot products on integer-valued BF16 inputs. It does not include
residuals, reductions, rank fences or simultaneous traffic in both
directions. The three raw sweeps contain microseconds per launch.

`plan.py` selects a common kernel for local and peer stores per shape
by minimizing the sum of their median times. This controls for GEMM
choice when measuring the effect of communication. The last two columns
of `shapes.csv` give the unconstrained minima for comparison.

## Engine benchmark

`live MODEL cut` loads Qwen3-32B BF16 once on four RTX A4500s, with
two TP pairs, two pipeline slots, 256 sequence slots and 160 tokens
per KV row. The engine tunes cuBLASLt as usual. Before benchmarking,
`PipelineEngine::tune_cutlass` measures original, local and peer paths
on real pipeline steps. It uses eight 128-token prompts for 512-row
prefill, then one-token prompts with eight generated tokens for
8/48/128-row decode. The decode estimate subtracts time to the last
first token and divides by seven. The mode must beat the original by
more than 1% on the median of three rotating trials. The selected mode
is cached by row count and phase. Other shapes use the original path.

The main workload uses synthetic prompts of 128 tokens, 32 greedy
outputs, fixed lengths and no EOS termination. Three runs rotate the
order of the six modes. Throughput includes prefill and generation,
excluding model load, calibration and tokenization.

| Mode | Prefill | Decode |
|---|---|---|
| dma | Original | Original |
| cut-local | CUTLASS local | CUTLASS local |
| cut-peer | CUTLASS mirror | CUTLASS mirror |
| cut-local-decode | Original | CUTLASS local |
| cut-decode | Original | CUTLASS mirror |
| cut-auto | Calibrated | Calibrated |

Each run checks exact token equality between local and mirrored execution
for both prefill policies. `diff_base` counts differing output positions
relative to the original in the same repetition. `diff_local` always
uses full CUTLASS local as its reference. An early difference can affect
all subsequent tokens. Neither counter measures model quality.

## Reproduce

From the benchmark crate, install CUTLASS headers and build both libraries.

```sh
uv pip install --no-deps --target .dist/cutlass nvidia-cutlass==3.8.0.0
bash bly.sh build
bash comparison/cutlass/build.sh
```

In a scratch directory on a four-GPU SM86 machine, put the live and
sweep binaries, libchug_cuda.so, libtp_cutlass.so and the contents of
this directory. Include this directory and the CUDA libraries in
LD_LIBRARY_PATH. Set MODEL to the model directory and run on idle GPUs.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for i in 1 2 3; do ./sweep >"sweep$i.csv" || exit 1; done
python3 plan.py
bash run.sh
python3 report.py
```

For other applications set CHUG_CUTLASS_PLAN to the plan file before
loading the engine. Call tune_cutlass before serving, or select an
explicit mode via set_boundary. Plans are immutable for the process
lifetime. Selecting cut-auto without calibration leaves all steps on
the original implementation.

## Results on bly

Calibration took 23.54 seconds after load. It selected the original
path for prefill and 8/48-row decode, and mirrored CUTLASS for 128-row
decode. The latter measured 77.63 ms versus 77.79 local and 81.75
original during calibration. The full 256-request workload gained 0.77%
with auto. Local and mirrored decode with original prefill reached 687.16
and 687.18 tokens/s respectively, with overlapping trial ranges. There
is no clear incremental benefit from peer stores at this size.

At 96 requests the full mirror path reached 548.00 tokens/s compared
with 542.56 local and 559.67 original. At 16 requests all six medians
were within 1% of the original. The two lower-concurrency auto results
use the same kernels as the original, so their small differences indicate
measurement variation.

Local and mirrored variants always matched for a fixed prefill policy.
Full CUTLASS differed from the original at 80/512, 323/3072 and 741/8192
token positions. With original prefill the counts were 0, 0 and 569/8192.
These results support keeping this path optional.
