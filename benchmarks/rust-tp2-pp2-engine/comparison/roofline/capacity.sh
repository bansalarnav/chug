#!/usr/bin/env bash
# Each point reserves C x (prompt + output) KV positions in a new process.
# Only successful full generations count as capacity. Allocation failures
# terminate this arm. Any other failure terminates the sweep.
set -euo pipefail
: "${MODEL:?set MODEL to the weights directory}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CHUG_GRAPH_SHAPES=1
export REPS=${REPS:-1} CHUNK=${CHUNK:-1024} MODES=base
export LEN=$((${PROMPT:-128}+${OUTPUT:-128}))
echo "tp,pp,memory,c,context,chunk,status,rate,ms,step_ms,output_hash" >"${CAP_TABLE:-capacity.csv}"
for tp in ${TPS:-2 1 4}; do
    for memory in ${MEMORY:-device host}; do
        unset CHUG_PP_LAYERS CHUG_HOST_EMBED CHUG_PP_SPLIT_HEAD CHUG_TP4_PEER_ONLY
        export MODES=base
        if [[ "$memory" == host ]]; then
            export CHUG_PP_LAYERS=auto CHUG_HOST_EMBED=1
        elif [[ "$memory" == clone && "$tp" == 1 ]]; then
            export CHUG_PP_SPLIT_HEAD=compare MODES=split-head
        elif [[ "$memory" == shard && "$tp" == 1 ]]; then
            export CHUG_PP_SPLIT_HEAD=shard CHUG_HOST_EMBED=1 MODES=split-head
        elif [[ "$memory" == peer && "$tp" == 4 ]]; then
            export CHUG_TP4_PEER_ONLY=1 CHUG_HOST_EMBED=1 MODES=tree4-ce
        elif [[ "$memory" != device ]]; then
            echo "invalid memory mode $memory for TP=$tp" >&2
            exit 1
        fi
        for c in ${POINTS:-224 240 256 272 288}; do
            [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 2
            stem="cap-$tp-$memory-$c"
            echo "$stem $(date)"
            values="$tp,$((4/tp)),$memory,$c,$LEN,$CHUNK"
            if timeout -k 5 "${TIMEOUT:-200}" ./roof "$MODEL" "$tp" "${c}x${PROMPT:-128}x${OUTPUT:-128}" >"$stem.csv" 2>"$stem.log"; then
                awk -F, -v key="$values" 'NR>1 {print key ",ok," $9 "," $10 "," $13 "," $22}' "$stem.csv" >> "${CAP_TABLE:-capacity.csv}"
            elif grep -Eiq 'out.of.memory|outofmemory|unable to allocate|cudaerrormemoryallocation|CUDA_ERROR_OUT_OF_MEMORY' "$stem.log"; then
                echo "$values,oom,,,," >>"${CAP_TABLE:-capacity.csv}"
                tail -2 "$stem.log"
                break
            else
                tail -8 "$stem.log" >&2
                exit 3
            fi
            tail -1 "${CAP_TABLE:-capacity.csv}"
        done
    done
done
