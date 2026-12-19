# chug

> **Warning:** this README was written by AI.

> **Work in progress:** The main inference engine in [`src/`](src/) is still incomplete. currently using a standalone experimental Rust/CUDA prototype in [`benchmarks/rust-tp2-pp2-engine/`](benchmarks/rust-tp2-pp2-engine/) to test and benchmark different parallelism, scheduling, memory, and kernel techniques before implementing the real engine.

## Custom Rust/CUDA Prototype vs. vLLM

All experiments below were run on **Qwen3-32B (BF16)** across **4× RTX A4500 20 GB** GPUs 

![Rust TP2+PP2 vs vLLM decode and prefill throughput, Qwen3-32B on 4x RTX A4500](benchmarks/rust-tp2-pp2-engine/qwen3-32b-tp2-pp2-vs-vllm.svg)

* **Initial TP2+PP2 sweep** (`128 in / 128 out`, C=1..112; `128..8K` prefill): Beat vLLM TP2+PP2 on all **14/14** decode and prefill points, reaching **1,123 tok/s** decode at C=112 (+30.3% vs vLLM peak, 0 preemptions), **3,089 tok/s** 4K prefill, and **57.9 ms** single-stream TPOT (88.4% of the 640 GB/s GDDR6 roofline) with exact 8/8 greedy parity.
* **Extended high-concurrency sweep** ([`comparison/summary.csv`](benchmarks/rust-tp2-pp2-engine/comparison/summary.csv)): Reached **1,533 tok/s at C=240** vs vLLM's 1,022 tok/s (+50.0% as vLLM hit KV capacity pressure). *(Note: Rust ran in-process while vLLM served localhost HTTP.)*

## Experiments & Results

### Hardware Roofline & Profiling
* **Measured hardware ceilings** ([`comparison/roofline/`](benchmarks/rust-tp2-pp2-engine/comparison/roofline/)): 591 GB/s GDDR6 bandwidth, 89.1 TFLOPS dense BF16, 51.7 GB/s NVLink, and 10.2 GB/s cross-pair PCIe.
* **Where time actually goes**: Pipeline stage transfers were only **0.23%** (TP2+PP2) and **0.09%** (PP4) of decode time, whereas TP4 collectives consumed **46.2% of prefill** and **37.7% of decode** time.

### What Worked Well
| Experiment | Location | Key Result |
|---|---|---|
| **Split-KV Long-Context Decode (FlashDecoding)** | [`comparison/roofline/`](benchmarks/rust-tp2-pp2-engine/comparison/roofline/) | **2.6×** faster `C=1, 8K` TP4 decode (`89.0 → 34.3 ms/tok`); `4K` decode **1.82×** (TP4), **1.44×** (TP2+PP2), **1.22×** (PP4). |
| **Virtual-Stage Interleaved PP (`V=2`, `V=4`)** | [`results_pp_research.csv`](benchmarks/rust-tp2-pp2-engine/results_pp_research.csv), [`results_pp_deep_dive.csv`](benchmarks/rust-tp2-pp2-engine/results_pp_deep_dive.csv) | Cuts `C=1` prefill bubble by `V×` at zero extra VRAM and exact parity: **+27–43%** single-request prefill (**3,473 tok/s** PP4 2K; **3,464 tok/s** TP2+PP2 4K; **3,173 tok/s** PP4 8K, +40% over TP4) and **−10.5%** PP4 P95 ITL under chunked P/D. |
| **Speculative Decoding on PP (`Qwen3-0.6B → 32B`)** | [`results_pp_research.csv`](benchmarks/rust-tp2-pp2-engine/results_pp_research.csv), [`results_pp_deep_dive.csv`](benchmarks/rust-tp2-pp2-engine/results_pp_deep_dive.csv) | Verifying `k=32` tokens adds only **+8.1% (PP4)** / **+9.0% (TP2+PP2)** step latency vs **+51.4% on TP4**. Exact lossless **2.82× geomean** on PP4 (up to **3.89× / 34.8 tok/s**, beating unspeculated TP4) and **2.36× geomean** on TP2+PP2 (up to **3.29× / 57.5 tok/s**); multi-wave pipelined verify added **+8.7%** on PP4 math. |
| **Intra-Layer Dual-Batch TP4 Overlap** | [`interleave.rs`](benchmarks/rust-tp2-pp2-engine/src/engine/worker/interleave.rs), [`comparison/roofline/`](benchmarks/rust-tp2-pp2-engine/comparison/roofline/) | Interleaving two full batches (`Attn A / B`, `MLP A / B` overlapped with `Reduce A / B`) gained **+5.8% to +10.3%** on prefill+decode (C=32..160, `983 → 1,084 tok/s`, exact token match) and **+17.0%** on above-ridge decode (`C=224`, `1,544 → 1,806 tok/s`, confirming the ~174-row roofline crossover). |
| **Hierarchical NVLink+PCIe TP4 Reduction** | [`comparison/roofline/`](benchmarks/rust-tp2-pp2-engine/comparison/roofline/) | Combined with dual-batch interleave, boosted TP4 by **+15.1% to +18.4%** (`C=32: 517 → 612`, `C=96: 916 → 1,072`, `C=160: 983 → 1,131 tok/s`; minor BF16 summation-order diffs). |
| **Continuous Batching & Mixed P/D Scheduling** | [`comparison/live/`](benchmarks/rust-tp2-pp2-engine/comparison/live/), [`comparison/roofline/`](benchmarks/rust-tp2-pp2-engine/comparison/roofline/) | Iteration-level scheduling with KV recycling gained **+60.8%** (mixed) to **+104.8%** (staggered) vs cohort batching; mixed P/D on paced arrivals improved TP4 **+25%** (`180 → 226 tok/s`, P95 E2E −26%) and PP4 **+26%** (`108 → 136 tok/s`, P95 ITL `530 → 380 ms`). |
| **Dynamic Prefill Load Balancing** | [`comparison/overlap/`](benchmarks/rust-tp2-pp2-engine/comparison/overlap/) | Longest-first slot assignment + shortest-first service improved mixed-length prefill+decode throughput by **+19.7%** (`239.8 → 287.2 tok/s`) with exact parity on grouped bursts. |
| **Asymmetric PP4 Layers & CPU `embed_tokens`** | [`results_pp_research.csv`](benchmarks/rust-tp2-pp2-engine/results_pp_research.csv), [`comparison/roofline/`](benchmarks/rust-tp2-pp2-engine/comparison/roofline/) | Balancing PP4 as `15/17/17/15` broke the C=192 OOM wall to reach **1,120 tok/s at C=224** (+9.6%). Offloading `embed_tokens` (1.45 GiB) to CPU pushed TP2+PP2 to **C=256 (1,548 tok/s)** with zero slowdown at C=240. |

### What Didn't Pan Out (and Why)
| Experiment | Location | Key Result |
|---|---|---|
| **PP Transfer Streams, 4-Way Async Ring & Boundary Tile-Streaming** | [`PIPELINE.md`](benchmarks/rust-tp2-pp2-engine/PIPELINE.md), [`comparison/ring/`](benchmarks/rust-tp2-pp2-engine/comparison/ring/), [`comparison/boundary/`](benchmarks/rust-tp2-pp2-engine/comparison/boundary/) | **<1%** throughput change: even with ~99% verified stream overlap, stage boundary transfers are <0.25% of step time on a single node. |
| **Extra Pipeline Slots (`4` on PP2, `8` on PP4)** | [`comparison/ring/`](benchmarks/rust-tp2-pp2-engine/comparison/ring/), [`comparison/boundary/`](benchmarks/rust-tp2-pp2-engine/comparison/boundary/) | Usually **slower** (−10% to −34%): halving decode microbatch size below the compute ridge point doubles weight memory reads. |
| **Custom Fused-TP GEMM & Row-Tiled TP Reductions** | [`comparison/live/`](benchmarks/rust-tp2-pp2-engine/comparison/live/), [`comparison/overlap/`](benchmarks/rust-tp2-pp2-engine/comparison/overlap/) | Custom GEMM trailed cuBLASLt by **~32%** at C=96; row-tiled cuBLASLt TP reductions regressed **−3% to −27%** from extra weight reads and launch overhead. |
| **Zero-SM DMA Column-Sliced (`N-Split`) TP4** | [`results_tp4_nsplit.csv`](benchmarks/rust-tp2-pp2-engine/results_tp4_nsplit.csv) | NCCL `N-Split` regressed (−9% to −25%) from SM contention; Copy-Engine DMA scaled monotonically (**+11.4%** decode, **+12.6–14.4%** prefill vs its unsplit DMA baseline), though the 2×-traffic prototype still trailed single-shot NCCL. |
| **CUTLASS 3.8 Epilogue Peer-Mirroring (TP2 NVLink)** | [`comparison/cutlass/`](benchmarks/rust-tp2-pp2-engine/comparison/cutlass/) | **+0.77%** auto-calibrated at C=256 (no meaningful gain over local CUTLASS; NVLink AllReduce is already tiny). |
| **Simulated Multi-Node TCP Streaming** | [`comparison/live/`](benchmarks/rust-tp2-pp2-engine/comparison/live/) | **+0.45–0.6%** at 1–10 Gbit/s (exact parity across 27 runs): limited because the receiver still waited for the full activation before starting the next stage. |

## Reference Baselines

External engine baselines (vLLM, SGLang, TurboMind, llama.cpp) on the same 4× RTX A4500 machine are archived in [`benchmarks/qwen3-32b/`](benchmarks/qwen3-32b/).

## Running the Main Crate

```sh
cargo run
```
