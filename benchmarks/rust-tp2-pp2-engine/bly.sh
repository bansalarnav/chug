#!/usr/bin/env bash
set -euo pipefail

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CRATE_ROOT/../.." && pwd)"
IMAGE_NAME="${CHUG_BUILDER_IMAGE:-chug-builder:rocky9-cuda13.2}"
BLY_HOST="${BLY_HOST:-bly}"
BLY_REMOTE_DIR="${BLY_REMOTE_DIR:-~/chug-bench-run}"
BLY_GPUS="${BLY_GPUS:-0,1,2,3}"
CHUG_ARCH="${CHUG_ARCH:-sm_86}"
CACHE_DIR="${CHUG_CACHE_DIR:-$HOME/.cache/chug-builder}"
DIST_DIR="$CRATE_ROOT/.dist"
SSH_CTL="/tmp/chug-bly-ssh-%C"
SSH_OPTS=(-o ControlMaster=auto -o ControlPersist=10m -o "ControlPath=$SSH_CTL")

run_in_container() {
  mkdir -p "$CACHE_DIR/cargo" "$CACHE_DIR/target-bench"
  docker run --rm --entrypoint "" \
    --user "$(id -u):$(id -g)" \
    -v "$CRATE_ROOT:/work" \
    -v "$CACHE_DIR/cargo:/cache/cargo" \
    -v "$CACHE_DIR/target-bench:/cache/target" \
    -w /work \
    -e CARGO_HOME=/cache/cargo \
    -e CARGO_TARGET_DIR=/cache/target \
    -e HOME=/tmp \
    -e CUDA_OXIDE_TARGET="$CHUG_ARCH" \
    "$IMAGE_NAME" \
    "$@"
}

cmd_build() {
  echo "==> Building chug-bench + CUDA C++ FlashAttention-2 kernels for $CHUG_ARCH..."
  mkdir -p "$DIST_DIR/bin" "$DIST_DIR/libs"
  run_in_container nvcc -shared -Xcompiler -fPIC -arch="$CHUG_ARCH" -O3 --use_fast_math --cudart=static \
    -I/work/.dist/cutlass/cutlass_library/source/include /work/cuda/kernels.cu -o /work/.dist/libs/libchug_cuda.so
  run_in_container cargo oxide build --arch "$CHUG_ARCH" -- --release --bins
  for binary in chug paired overlap live roof; do
    cp -f "$CACHE_DIR/target-bench/release/$binary" "$DIST_DIR/bin/$binary"
  done
  if [[ ! -f "$DIST_DIR/libs/libcublasLt.so.13" && -d "$REPO_ROOT/.bly-dist/libs" ]]; then
    cp -a "$REPO_ROOT/.bly-dist/libs/." "$DIST_DIR/libs/"
  fi
}

cmd_sync() {
  ssh "${SSH_OPTS[@]}" "$BLY_HOST" "mkdir -p ${BLY_REMOTE_DIR}/bin ${BLY_REMOTE_DIR}/libs"
  rsync -az --delete -e "ssh ${SSH_OPTS[*]}" "$DIST_DIR/bin/" "${BLY_HOST}:${BLY_REMOTE_DIR}/bin/"
  rsync -az -e "ssh ${SSH_OPTS[*]}" "$DIST_DIR/libs/" "${BLY_HOST}:${BLY_REMOTE_DIR}/libs/"
}

cmd_run() {
  if [[ $# -gt 0 && "$1" == "--" ]]; then shift; fi
  cmd_build
  cmd_sync
  local quoted_args=""
  if [[ $# -gt 0 ]]; then quoted_args="$(printf ' %q' "$@")"; fi
  ssh "${SSH_OPTS[@]}" -t "$BLY_HOST" \
    "export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${BLY_GPUS} LD_LIBRARY_PATH=${BLY_REMOTE_DIR}/libs\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}; exec ${BLY_REMOTE_DIR}/bin/chug${quoted_args}"
}

case "${1:-}" in
  build) shift; cmd_build "$@" ;;
  sync) shift; cmd_sync "$@" ;;
  run) shift; cmd_run "$@" ;;
  *) echo "Usage: $0 <build|sync|run> [args...]"; exit 1 ;;
esac
