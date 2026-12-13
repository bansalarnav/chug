# Pipeline transfer experiment

The coordinator assigns each request to a slot. A slot owns one hidden-state
buffer per GPU. Within a stage, all slots share layer scratch and run on one
compute stream. Different stages can run different slots at the same time.

With `CHUG_PP_OVERLAP=1`, each non-final rank records a CUDA event after the
last layer. A separate stream waits on that event and copies the hidden rows
to the corresponding rank in the next stage. That rank waits for the copy
event before consuming the rows. The sender can start the next slot while
the copy is in flight. A slot becomes reusable only after every final-stage
rank has returned its sample or chunk acknowledgement.

`CHUG_PP_OVERLAP=0` puts copies back on the producer's compute stream.
`CHUG_PP_SLOTS` defaults to the pipeline depth. For PP2, setting it to 3
allows one more independent microbatch at a cost of one extra hidden buffer
per GPU (10 MiB for 1024 rows of 5120 BF16 elements). Set `--max-seqs` at
least as high as the requested slot count when adding slots. More slots
divide a fixed request burst into smaller matrix multiplies. One request
can only overlap prompt chunks, since each decode step needs the prior token.

## Reproduce on four GPUs

Use the release binary with the CUDA libraries on `LD_LIBRARY_PATH`, and
`MODEL` pointing to the local Qwen3-32B BF16 directory.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CHUG_PP_SLOTS=3 ./chug verify --model "$MODEL" --max-batch-tokens 1024
CHUG_PP_SLOTS=3 ./chug pp-bench --model "$MODEL" --max-batch-tokens 1024 \
  --concurrencies 16,96,192 --input-len 128 --output-len 32 --reps 3
```

`pp-bench` warms each schedule and reverses the order between repetitions.
It measures wall time including prefill and sampling. Throughput counts
output tokens only. It checks exact output equality between the same-depth
runs using one stream and separate streams. Different microbatch sizes may
select different GEMMs and round differently. One slot serializes stages
during decode but still allows chunked prefill, one chunk at a time.

## Inspect overlap

```sh
CHUG_PP_TRACE=1 CHUG_PP_SLOTS=2 ./chug bench --model "$MODEL" \
  --max-batch-tokens 1024 --concurrencies 96 --input-len 128 \
  --output-len 24 --reps 1 2>trace.log
python3 pp_trace.py <trace.log
```

Trace collection records up to 512 steps per sending GPU, including warmup.
The summary groups by GPU and row count. It intersects each copy interval
with compute intervals on the same GPU, then divides the total intersection
by total copy time. These CUDA event intervals can include stalls and launch
gaps. They measure stream overlap, not simultaneous hardware utilization.
Keep tracing disabled for throughput comparisons.

## Measurements on bly

On four RTX A4500s, Qwen3-32B BF16, TP2+PP2, the same-process sweep
(`pp_results.csv`) produced identical token IDs for both two-slot schedules
in all nine paired comparisons. At 192 requests the original two-slot
schedule was 1.82× as fast as serial execution. Changing only the transfer
stream moved median throughput by less than 0.4% at each concurrency.
The extra slot reduced throughput at all three points.

The separate 96-request trace (`pp_overlap.csv`) shows why the overlap
percentage can be misleading. With two slots, sending 1024 rows took
about 2.03 ms per GPU against 240 ms of stage compute. Three slots hid
over 99% of those copy intervals, but split each decode step into three
32-row operations instead of two 48-row operations. Each smaller operation
still occupied the first stage for about 31 ms, close to the 32 ms for
48 rows. Splitting an already completed activation into smaller transfers
would leave very little additional time to recover.

For the smaller chunk checks, run `bench` with the same input/output lengths,
`--concurrencies 16,96 --max-seqs 192 --reps 3`, two slots, and
`--max-batch-tokens 512` or `256`. These use separate process launches and
fresh autotuning, so small differences should be treated cautiously.
