#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python}"
output="${1:-runs/nofo_joint_optuna}"
archive="${2:-runs/grokformer_reproduction}"
datasets=(texas cora actor photo citeseer pubmed)
families=(original modified grok)
for stage in dev freeze confirm; do
    for dataset in "${datasets[@]}"; do
        for family in "${families[@]}"; do
            "$python_bin" -B -u -m scripts.tune_nofo_joint --stage "$stage" --dataset "$dataset" \
                --family "$family" --output "$output" --archive "$archive" --device "${DEVICE:-cuda:0}"
        done
    done
done
