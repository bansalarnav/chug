#!/bin/bash
set -eu
source <(sed '/^case /,$d' bly.sh)
CRATE_ROOT="$PWD"
mkdir -p .dist/bin .dist/libs
python3 comparison/cutlass/generate.py
run_in_container bash -ec '
export flags="-I/work -I/work/.dist/cutlass/cutlass_library/source/include -std=c++17 -arch=sm_86 -O3 --expt-relaxed-constexpr -Xcompiler=-fPIC"
ls .dist/tp/*.cu | xargs -P6 -n1 bash -c '\''nvcc $flags -c "$0" -o "$0.o"'\''
nvcc -shared -arch=sm_86 --cudart=static .dist/tp/*.cu.o -o .dist/libs/libtp_cutlass.so
'
run_in_container nvcc -arch=sm_86 -O3 comparison/cutlass/sweep.cu -L.dist/libs -ltp_cutlass -lcublasLt -o .dist/bin/sweep
