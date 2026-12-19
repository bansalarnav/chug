#!/bin/bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID CHUG_CUTLASS_PLAN="$PWD/plan.txt"
unset CHUG_BOUNDARY CHUG_GRAPH_SHAPES CHUG_PP_RING CHUG_PP_SLOTS CHUG_PP_MERGE
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
timeout -k 10 950 ./live "$MODEL" cut >engine.csv 2>engine.log
