#!/usr/bin/env bash
set -euo pipefail

dataset=${1:?usage: bash large_graph_opt/train_selected.sh DATASET DATA_ROOT OUTPUT_DIR [DEVICE]}
data_root=${2:?missing dataset root}
output=${3:?missing output directory}
device=${4:-npu:0}
project=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
common=(python -m large_graph_opt.train_full_band --dataset "$dataset" --root "$data_root"
        --out "$output" --device "$device" --structure --standardize --width 128 --depth 3
        --lr .005 --decay .0005 --attention-dropout .4)
case "$dataset" in
    roman-empire)
        "${common[@]}" --feature-dropout .45 --epochs 2000 --patience 300 \
            --seed 42 --splits 0 1 2 3 4 5 6 7 8 9
        ;;
    ogbn-arxiv)
        for seed in 42 43 44; do
            "${common[@]}" --feature-dropout .3 --epochs 1000 --patience 100 --seed "$seed" --splits 0
        done
        ;;
    *) echo "Choose roman-empire or ogbn-arxiv" >&2; exit 2 ;;
esac
