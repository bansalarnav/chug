#!/usr/bin/env bash
# Same pairwise reduction and directed payload size in every run.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID REDUCE_DMA=1
for impl in once split gather; do
    unset EARLY_GATHER
    test "$impl" != gather || export EARLY_GATHER=1
    parts="2 4 8"
    test "$impl" != once || parts=0
    for stripes in $parts; do
        [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || exit 2
        echo "$impl $stripes $(date)"
        STRIPES=$stripes timeout -k 5 120 ./reduce > "stripe-$impl-$stripes.csv"
        tail -1 "stripe-$impl-$stripes.csv"
    done
done
