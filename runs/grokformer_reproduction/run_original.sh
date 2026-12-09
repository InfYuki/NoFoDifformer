#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p original
while IFS= read -r line; do
  [[ "$line" =~ ^python\ train.py\ --dataset\ (cora|citeseer|pubmed|photo|actor|texas)\  ]] || continue
  dataset=${BASH_REMATCH[1]}
  read -ra args <<< "$line"
  (cd upstream; /root/miniconda3/envs/diff/bin/python -u train_compatible.py "${args[@]:2}" --cuda 0) > "original/$dataset.log" 2>&1
done < upstream/run.sh
