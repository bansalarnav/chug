#!/bin/bash
# Invoke from the benchmark crate.
set -eu
source <(sed '/^case /,$d' bly.sh)
CRATE_ROOT="$PWD"
mkdir -p .dist/bin .dist/libs
case "${1:-all}" in
test)
    run_in_container cargo oxide test --arch "$CHUG_ARCH" -- --release --lib
    ;;
probes)
    run_in_container nvcc -O3 -arch="$CHUG_ARCH" comparison/roofline/limits.cu -lcublas -o .dist/bin/limits
    run_in_container bash -ec 'g++ -O2 -shared -fPIC -I/usr/local/cuda/include comparison/roofline/activity.cpp -L/usr/local/cuda/lib64 -lcupti -o .dist/roof.so; cp -L /usr/local/cuda/lib64/libcupti.so.13 .dist/libcupti.so.13'
    ;;
reduce)
    run_in_container nvcc -O3 -arch="$CHUG_ARCH" comparison/roofline/reduce.cu -L.dist/libs -lchug_cuda -lnccl -o .dist/bin/reduce
    ;;
attention)
    run_in_container nvcc -O3 -arch="$CHUG_ARCH" comparison/roofline/attention.cu -L.dist/libs -lchug_cuda -o .dist/bin/attention
    ;;
cuda)
    run_in_container nvcc -shared -Xcompiler -fPIC -arch="$CHUG_ARCH" -O3 --use_fast_math --cudart=static --expt-relaxed-constexpr \
        -I/work/.dist/cutlass/cutlass_library/source/include /work/cuda/kernels.cu -o /work/.dist/libs/libchug_cuda.so
    ;;
all)
    run_in_container cargo oxide build --arch "$CHUG_ARCH" -- --release --bins
    for binary in chug paired overlap live roof; do
        if test -e "$CACHE_DIR/target-bench/release/$binary"; then cp -f "$CACHE_DIR/target-bench/release/$binary" .dist/bin/; fi
    done
    ;;
*)  run_in_container cargo oxide build --arch "$CHUG_ARCH" -- --release --bin "$1"
    cp -f "$CACHE_DIR/target-bench/release/$1" .dist/bin/ ;;
esac
