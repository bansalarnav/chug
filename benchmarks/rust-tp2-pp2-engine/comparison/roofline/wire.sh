#!/usr/bin/env bash
# Compare the same sequence of BF16 additions with whole and striped DMA.
set -euo pipefail
export TPS=4 CHUNKS=2048 STRICT=1 REPS=${REPS:-3} CHUG_GRAPH_SHAPES=4
export MODES=paired+tree4-ce,paired+tree4-stream
TAG=wire JOBS="53x105x36,96x128x64,149x158x44" bash run.sh
TAG=wiretext WORKLOAD=ragged JOBS="31x157x34,86x303x43" bash run.sh
TAG=wirenone CHUNKS=1024 JOBS="17x71x36,63x105x48,134x103x48,240x21x38" MODES=tree4-ce,tree4-stream bash run.sh
TAG=wiretime CHUNK=2048 JOBS="96x128x1" REPS=1 bash profile.sh
