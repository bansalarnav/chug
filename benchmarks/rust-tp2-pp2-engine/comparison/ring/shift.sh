#!/bin/bash
# Follow-up with one layer moved to the first stage.
set -eu
export CHUG_PP_LAYERS=33,31 CHUG_PP_RING=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export CHUG_PP_SLOTS=4
timeout 90 ./shift verify --model "$MODEL" --max-batch-tokens 1024 >shift-verify.csv 2>shift-verify.log
tail -1 shift-verify.csv
for n in 4 2; do
    export CHUG_PP_SLOTS=$n
    LD_PRELOAD="$PWD/activity.so" timeout 120 ./shift ring-profile --model "$MODEL" --max-batch-tokens 1024 --concurrencies 96 --input-len 128 --output-len 24 >shift$n.csv 2>shift$n.log
    gzip -c activity.csv >shift$n.csv.gz
done
timeout 240 ./shift ring-bench --model "$MODEL" --max-batch-tokens 1024 --concurrencies 96,192 --input-len 128 --output-len 32 --reps 3 >shift.csv 2>shift.log
tail -2 shift.csv
export CHUG_PP_SLOTS=4
timeout 180 ./shift bench --model "$MODEL" --max-batch-tokens 1024 --concurrencies 96,192 --input-len 128 --output-len 32 --reps 3 >shift-throughput.csv 2>shift-throughput.log
# The original bench CLI prints a comma-separated device list inside layout.
sed -i '2,$s/^\(.*\])\),/"\1",/' shift-throughput.csv
