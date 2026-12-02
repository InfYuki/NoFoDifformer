#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: bash scripts/run_dataset_optuna.sh DATASET [extra Python options]" >&2
    exit 2
fi

DATASET="$1"
shift
case "$DATASET" in
    cora|citeseer|pubmed|photo|actor|texas) ;;
    *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_ID="${CUDA_ID:-0}"
TRIALS="${TRIALS:-24}"
LOG_DIR="${LOG_DIR:-runs/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${DATASET}_optuna_$(date +%Y%m%d_%H%M%S).log"
echo "Saving log to $LOG_FILE"

"$PYTHON_BIN" -c 'import torch, optuna, ogb' || {
    echo "Missing training dependencies in $PYTHON_BIN" >&2
    exit 1
}

"$PYTHON_BIN" -m scripts.tune_nofo \
    --dataset "$DATASET" --cuda "$CUDA_ID" --trials "$TRIALS" \
    --split-seeds 1 2 3 4 5 6 7 8 9 10 \
    --epoch 2000 --patience 200 \
    "$@" 2>&1 | tee "$LOG_FILE"
