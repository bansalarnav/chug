#!/usr/bin/env bash
# Each pair uses identical GEMM heuristics and active projections on a new load.
# Compare hashes between processes before counting a memory saving.
set -euo pipefail
export CHUNKS=1024 STRICT=1 REPS=2 CHUG_GRAPH_SHAPES=2 CHUG_AUTOTUNE=0
export JOBS="1x101x25,23x187x33,97x153x26"
export WORKLOAD=ragged
TAG=replica TPS=1 MODES=split-head CHUG_PP_SPLIT_HEAD=compare bash run.sh
TAG=shard TPS=1 MODES=split-head CHUG_PP_SPLIT_HEAD=shard CHUG_HOST_EMBED=1 bash run.sh
TAG=comm TPS=4 MODES=tree4-ce,paired+tree4-ce STRICT=0 bash run.sh
TAG=peer TPS=4 MODES=tree4-ce,paired+tree4-ce CHUG_TP4_PEER_ONLY=1 CHUG_HOST_EMBED=1 STRICT=0 bash run.sh
for pair in 'replica-1 shard-1' 'comm-4 peer-4'; do
    set -- $pair
    diff <(cut -d, -f4-8,22 "$1-1024.csv") <(cut -d, -f4-8,22 "$2-1024.csv") || { echo "mismatch $pair"; exit 2; }
done
