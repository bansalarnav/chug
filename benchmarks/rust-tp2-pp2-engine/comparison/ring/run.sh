#!/bin/bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID CHUG_PP_RING=1 CHUG_PP_SLOTS=4
run() {
    local label=$1 mode=$2
    shift 2
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    echo "Starting $label $(date)"
    timeout -k 10 600 ./chug "$mode" --model "$MODEL" --max-batch-tokens 1024 "$@" >"$label.csv" 2>"$label.log" || { tail -15 "$label.log"; return 1; }
    tail -2 "$label.csv"
}
case "$1" in
verify)
    run verify verify
    CHUG_PP_MERGE=1 run merged verify
    ;;
profile)
    for mode in 4 2 0; do
        export CHUG_PP_SLOTS=$mode
        if [[ $mode = 0 ]]; then export CHUG_PP_RING=0 CHUG_PP_SLOTS=2; fi
        LD_PRELOAD="$PWD/activity.so" run trace$mode ring-profile --concurrencies 96 --input-len 128 --output-len 24 --reps 1
        gzip -c activity.csv > "trace$mode.csv.gz"
    done
    ;;
bench)
    run paired ring-bench --concurrencies 96,192 --input-len 128 --output-len 32 --reps 3
    ;;
esac
