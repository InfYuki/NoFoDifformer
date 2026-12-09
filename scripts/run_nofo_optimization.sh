#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python}"
out="${1:-runs/nofo_candidates}"
datasets=(texas cora actor photo citeseer pubmed)
for stage in dev freeze confirm; do
    for dataset in "${datasets[@]}"; do
        "$python_bin" -B -u -m scripts.train_nofo_candidates --dataset "$dataset" --stage "$stage" --output "$out" --device "${DEVICE:-cuda:0}"
    done
done
