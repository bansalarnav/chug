#!/usr/bin/env bash
# Run from an isolated working directory with paired, CUDA libraries and venv.
set -euo pipefail
model=${MODEL:?Set MODEL to the staged model directory}
phase=$1
case "$phase" in
  decode) points=1,16,32,48,64,80,96,112,128,160,192,224,240 ;;
  prefill) points=128,512,1024,2048,4096,8192 ;;
  *) exit 2 ;;
esac
points=${POINTS:-$points}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export XDG_CACHE_HOME=$PWD/cache HF_HOME=$PWD/hf TMPDIR=$PWD/tmp
export CUDA_CACHE_PATH=$PWD/cache/cuda TRITON_CACHE_DIR=$PWD/cache/triton
export FLASHINFER_WORKSPACE_BASE=$PWD TORCH_EXTENSIONS_DIR=$PWD/cache/torch
export OMP_NUM_THREADS=4 MAX_JOBS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
if nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1<19900 {busy=1} END {exit !busy}'; then
  echo "GPUs in use" >&2
  exit 1
fi
if [[ $2 == rust ]]; then
  export LD_LIBRARY_PATH=$PWD:${CHUG_LIBS:?Set CHUG_LIBS}
  exec ./paired "$model" "$phase" "$points"
fi
source venv/bin/activate
export CUDA_HOME=$PWD/venv/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
if [[ $phase == decode ]]; then
  export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
  flags=(--max-model-len 256 --max-num-seqs 240 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.95)
else
  flags=(--max-model-len 9216 --max-num-seqs 96 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.88)
fi
port=${PORT:-18371}
setsid python -m vllm.entrypoints.openai.api_server --model "$model" \
  --served-model-name qwen3-32b --host 127.0.0.1 --port "$port" --dtype bfloat16 \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 --distributed-executor-backend mp \
  --no-enable-prefix-caching --enable-chunked-prefill --generation-config vllm \
  "${flags[@]}" >"server-$phase.log" 2>&1 &
pid=$!
stop_server() {
  kill -TERM -- "-$pid" 2>/dev/null || true
  wait "$pid" || true
}
trap stop_server EXIT
for i in {1..360}; do
  kill -0 "$pid" || exit 1
  if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then
    python serve_bench.py "$phase" "$points" --port "$port"
    exit 0
  fi
  sleep 2
done
exit 1
