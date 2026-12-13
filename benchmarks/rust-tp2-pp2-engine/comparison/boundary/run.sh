#!/usr/bin/env bash
# Run next to chug and libchug_cuda.so on four idle GPUs. Set MODEL and LD_LIBRARY_PATH.
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID CHUG_PP_RING=1
run() {
    local name=$1 pp=$2 sweep=$3 c=$4 cap=$5 chunk=$6 reps=$7
    local tp=$((4 / pp))
    export CHUG_PP_SLOTS=$((2 * pp)) CHUG_SWEEP=$sweep CHUG_TOKEN_DIR=$name-tokens
    mkdir -p "$CHUG_TOKEN_DIR"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 20
    echo "$(date) $name"
    timeout -k 10 1200 "${CHUG_BIN:-./chug}" boundary-bench --model "$MODEL" --tp "$tp" --pp "$pp" --concurrencies "$c" \
        --max-seqs "$cap" --max-seq-len 160 --max-batch-tokens "$chunk" --input-len 128 --output-len 32 --reps "$reps" \
        >"$name.csv" 2>"$name.log" || { tail -8 "$name.log"; return 1; }
    tail -2 "$name.csv"
}
verify() {
    local pp=$1
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 20
    CHUG_PP_SLOTS=$pp CHUG_BOUNDARY=stream timeout 110 ./chug verify --model "$MODEL" --max-batch-tokens 1024 \
        --tp "$((4 / pp))" --pp "$pp" >"verify$pp.txt" 2>"verify$pp.log"
    tail -1 "verify$pp.txt"
}
case "$1" in
kernel)
    verify 4
    run pp4 4 all 96,192 192 1024 3
    verify 2
    run tp2 2 kernel 96 96 1024 3
    ;;
capacity)
    run cap2 2 capacity 96,128,160,192,256,320,384 384 512 3
    ;;
ppcap)
    run cap4 4 capacity 128,160,240,256,288 288 512 3
    ;;
custom) shift; run "$@" ;;
esac
