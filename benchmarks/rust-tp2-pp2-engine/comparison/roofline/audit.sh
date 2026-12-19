#!/usr/bin/env bash
# Run in an otherwise idle four-GPU environment with the inference shared
# libraries in LD_LIBRARY_PATH. Reference Python uses torch's own libraries.
set -euo pipefail
: "${MODEL:?set MODEL}" "${CORPUS:?set CORPUS}" "${PYTHON:?set PYTHON}" "${TAG:?set TAG}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID WORKLOAD=corpus FORCE_CORPUS=1
files=()
for tp in ${TPS:-4 2 1}; do
    case $tp in
        4) export CHUNK=2048 MODES="${AUDIT_TP4:-base@1024,paired,paired+prefetch+ordered4,paired+tree4-ce}" ;;
        2) export CHUNK=1024 MODES="${AUDIT_TP2:-base,ordered4+prefetch,packed+fill+ordered4+prefetch,paired}" ;;
        1) export CHUNK=1024 MODES="${AUDIT_PP4:-base,ordered4+prefetch,packed+fill+ordered4+prefetch}" ;;
        *) exit 3 ;;
    esac
    file="$TAG-$tp.jsonl"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    timeout -k 5 1200 ./roof "$MODEL" "$tp" "${JOBS:-43x271x24,7x1163x36}" >"$file" 2>"$TAG-$tp.log" || { tail -10 "$TAG-$tp.log"; exit 1; }
    files+=("$file")
done
env -u LD_LIBRARY_PATH "$PYTHON" audit.py "$MODEL" "${files[@]}" --gpus "${GPUS:-4}" --batch "${REF_BATCH:-2}" >"$TAG.csv" 2>"$TAG-reference.log" || { tail -15 "$TAG-reference.log"; exit 2; }
tail -2 "$TAG.csv"
