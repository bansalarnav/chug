#!/bin/bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
test -n "$MODEL"
jobs=${JOBS:-1x128x16,32x128x16,96x128x16,192x128x16}
for tp in ${TPS:-4 2 1}; do
    out=${TAG:-base}-$tp
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 2
    echo "$out $(date)"
    TRACE=1 REPS=1 timeout -k 5 450 env LD_PRELOAD="$PWD/roof.so" ./roof "$MODEL" "$tp" "$jobs" >"$out.csv" 2>"$out.log" || { tail -10 "$out.log"; exit 1; }
    gzip -c activity.csv >"$out.csv.gz"
    tail -2 "$out.csv"
done
