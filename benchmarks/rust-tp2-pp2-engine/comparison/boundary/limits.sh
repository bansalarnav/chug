#!/bin/bash
set -eu
# Start cold at C384, then switch to C192 with a three-shape graph budget.
export CHUG_GRAPH_SHAPES=3
bash run.sh custom only384 2 capacity 384,192 384 512 3 || bash run.sh custom compact384 2 capacity 384 384 256 3
if ! grep -q '^1,4,288,2,' cap4.csv; then
    bash run.sh custom only288 4 capacity 288 288 512 3
fi
CHUG_PP_LAYERS=15,17,17,15 bash run.sh custom balanced320 4 capacity 320 320 512 3
echo limits_done
CHUG_PP_LAYERS=15,17,17,15 CHUG_GRAPH_SHAPES=3 bash run.sh custom balanced352 4 capacity 352 352 512 3
