#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?dataset required}
unit=${2:?unit required}
arm=${3:?arm required}
device=${4:?device required}
output=${5:?output directory required}
shift 5
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -u -m large_graph_opt.round2.screen --dataset "$dataset" --unit "$unit" \
    --arm "$arm" --device "$device" --root data --out "$output" "$@"
