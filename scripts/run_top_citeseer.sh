#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_ID="${CUDA_ID:-0}"
TOP_K="${TOP_K:-3}"
LOG_DIR="${LOG_DIR:-runs/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/citeseer_top_configs_$(date +%Y%m%d_%H%M%S).log"
echo "Saving log to $LOG_FILE"

"$PYTHON_BIN" -m scripts.evaluate_top_configs \
    --dataset citeseer \
    --search-dir runs/nofo_optuna/citeseer \
    --output-dir runs/nofo_top3_test/citeseer \
    --cuda "$CUDA_ID" \
    --top-k "$TOP_K" \
    "$@" 2>&1 | tee "$LOG_FILE"
