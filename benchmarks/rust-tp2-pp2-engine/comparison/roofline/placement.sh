#!/usr/bin/env bash
# Counterbalance host order and disable the noisy start-up search. Peer
# pairing is the same in both orientations. Only run on the two-pair layout.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CHUG_AUTOTUNE=0 MODES=base
export CHUNKS=1024 STRICT=1 REPS=2
export JOBS=${JOBS:-37x213x18,119x129x37}
export CHUG_GRAPH_SHAPES=2
for round in a b c d; do
    case $round in
        a|d) order=0,1,2,3 ;;
        b|c) order=3,2,1,0 ;;
    esac
    for tp in ${PLACEMENTS:-1 2}; do
        [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 2
        # Leave the monitoring process outside CUDA_VISIBLE_DEVICES so the
        # reported index always names a physical board. Sample once a second.
        nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 1000 >"telemetry-$round-$tp.txt" &
        monitor=$!
        trap 'kill "$monitor" 2>/dev/null || true' EXIT
        CUDA_VISIBLE_DEVICES=$order TAG="orient$round" TPS=$tp bash run.sh
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" || true
        trap - EXIT
    done
done
