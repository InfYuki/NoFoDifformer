#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: bash scripts/run_dataset_top.sh DATASET [extra Python options]" >&2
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
TOP_K="${TOP_K:-3}"
SEARCH_DIR="${SEARCH_DIR:-runs/nofo_optuna/$DATASET}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/nofo_top3_test/$DATASET}"
LOG_DIR="${LOG_DIR:-runs/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${DATASET}_top_configs_$(date +%Y%m%d_%H%M%S).log"
echo "Saving log to $LOG_FILE"

"$PYTHON_BIN" -m scripts.evaluate_top_configs \
    --dataset "$DATASET" --search-dir "$SEARCH_DIR" \
    --output-dir "$OUTPUT_DIR" --cuda "$CUDA_ID" --top-k "$TOP_K" \
    "$@" 2>&1 | tee "$LOG_FILE"
