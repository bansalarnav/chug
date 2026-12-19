#!/bin/bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID CHUG_GRAPH_SHAPES=8
run(){
    local label=$1
    shift
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 2
    echo "starting $label $(date)"
    timeout -k 5 540 "$@" >"$label.csv" 2>"$label.log" || { tail -5 "$label.log"; return 1; }
    tail -2 "$label.csv"
}
run arrivals ./live "$MODEL" arrivals
CHUG_BOUNDARY=layer-stream run verify ./chug verify --model "$MODEL" --max-batch-tokens 512
mv verify.csv verify.txt
run tp ./live "$MODEL" tp
run reuse ./live "$MODEL" check
echo done
