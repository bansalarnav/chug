#!/usr/bin/env bash
# Only the KV address mapping changes between the first two arms.
# The concurrent runs below change admission at a fixed KV byte budget.
set -euo pipefail
: "${CORPUS:?set CORPUS}"
export WORKLOAD=corpus CHUNKS=1024 REPS=${REPS:-2} STRICT=0
export CHUG_AUTOTUNE=0 CHUG_GRAPH_SHAPES=3
export TPS="${TPS:-4 2 1}"
prefix=${PREFIX:-q}
for tp in $TPS; do
    kernels=packed+prefetch+ordered4
    if [[ $tp == 4 ]]; then
        kernels=paired+prefetch+ordered4
    fi
    export JOBS=31x273x21,58x339x24 MODES="base,$kernels"
    TAG="${prefix}uniformkv" TPS="$tp" bash run.sh
    TAG="${prefix}offsetkv" TPS="$tp" CHUG_KV_TOKENS=18000 bash run.sh
    left="${prefix}uniformkv-$tp-1024.csv"
    right="${prefix}offsetkv-$tp-1024.csv"
    diff <(cut -d, -f4-8,22 "$left") <(cut -d, -f4-8,22 "$right") || {
        echo "KV addressing changed output IDs at TP=$tp"
        exit 3
    }
done
export JOBS=287x351x33 LIVE_CAP=64 ARRIVAL_US=0 MODES="packed+mixed/512"
# 64 slots of 384 tokens apiece vs 24576 positions shared by up to 192
# active requests. No change to weights, same number of jobs and tokens.
TAG="${prefix}fixedslots" bash run.sh
export CHUG_KV_TOKENS=24576
TAG="${prefix}samecap" REPS=1 bash run.sh
TAG="${prefix}flexslots" LIVE_CAP=192 bash run.sh
# Force allocation stalls, fragmentation, and immediate reuse, including
# early reuse of the most recently freed spans. Compare fixed-prefix
# predictions across two identical schedules on a very small budget.
TAG="${prefix}recycle" AGREEMENT=1 CHUG_KV_TOKENS=1271 LIVE_CAP=21 JOBS=51x277x15 MODES="base,packed" REPS=1 bash run.sh
