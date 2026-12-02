#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_ID="${CUDA_ID:-0}"
TRIALS="${TRIALS:-24}"
LOG_DIR="${LOG_DIR:-runs/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/citeseer_optuna_$(date +%Y%m%d_%H%M%S).log"
echo "Saving log to $LOG_FILE"

"$PYTHON_BIN" -c 'import torch, optuna, ogb' || {
    echo "Missing training dependencies. Activate the project environment and install Optuna before running." >&2
    exit 1
}

"$PYTHON_BIN" -m scripts.tune_nofo \
    --dataset citeseer \
    --cuda "$CUDA_ID" \
    --trials "$TRIALS" \
    --split-seeds 1 2 3 4 5 6 7 8 9 10 \
    --epoch 2000 \
    --patience 200 \
    "$@" 2>&1 | tee "$LOG_FILE"
