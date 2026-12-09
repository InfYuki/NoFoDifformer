#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
d=runs/grokformer_reproduction
while [[ -r /proc/3540/stat ]] && [[ "$(awk '{print $3}' /proc/3540/stat 2>/dev/null || true)" != Z ]]; do sleep 5; done
for dataset in cora citeseer pubmed photo actor texas; do
    for seed in $(seq 1 10); do
        /root/miniconda3/envs/diff/bin/python -u "$d/matched.py" --dataset "$dataset" --seed "$seed"
    done
done
touch "$d/matched_complete"
