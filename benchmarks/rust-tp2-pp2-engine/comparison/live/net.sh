#!/bin/bash
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 2
unset CHUG_PP_RING CHUG_BOUNDARY
: >receiver.log
CUDA_VISIBLE_DEVICES=2,3 timeout -k 5 360 ./live "$MODEL" receive 127.0.0.1:0 2>receiver.log &
listener=$!
trap 'kill "$listener" 2>/dev/null || true' EXIT
for i in {1..200}; do
    grep -q '^ready ' receiver.log && break
    sleep 0.1
done
address=$(awk '/^ready /{print $2;exit}' receiver.log)
test -n "$address"
CUDA_VISIBLE_DEVICES=0,1 timeout -k 5 340 ./live "$MODEL" send "$address" >tcp.csv 2>sender.log
wait "$listener"
trap - EXIT
tail -3 tcp.csv
