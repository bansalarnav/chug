#!/usr/bin/env bash
# Run a warmed, uninstrumented series. Each row is a full generation.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
: "${MODEL:?set MODEL to the model directory}"
: "${TAG:?set TAG to a fresh run name}"
: "${MODES:=base,packed}"
export MODES
for tp in ${TPS:-2 1 4}; do
    for chunk in ${CHUNKS:-512}; do
        out="$TAG-$tp-$chunk"
        [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || exit 2
        echo "$out $(date)"
        CHUNK="$chunk" timeout -k 5 "${TIMEOUT:-1200}" ./roof "$MODEL" "$tp" "${JOBS:-32x128x32,96x128x32,192x128x32}" >"$out.csv" 2>"$out.log" || { tail -10 "$out.log"; exit 1; }
        tail -2 "$out.csv"
    done
done
