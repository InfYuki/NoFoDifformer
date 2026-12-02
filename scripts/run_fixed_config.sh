#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash scripts/run_fixed_config.sh DATASET CONFIG_JSON [extra Python options]" >&2
    exit 2
fi

DATASET="$1"
CONFIG_JSON="$2"
shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_ID="${CUDA_ID:-0}"
EPOCHS="${EPOCHS:-2000}"
PATIENCE="${PATIENCE:-200}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
CONFIG_NAME="$(basename "${CONFIG_JSON%.json}")"
OUTPUT_DIR="${OUTPUT_DIR:-runs/nofo_fixed/${DATASET}/${CONFIG_NAME}_${RUN_ID}}"
LOG_DIR="${LOG_DIR:-runs/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${DATASET}_${CONFIG_NAME}_${RUN_ID}.log"
echo "Saving log to $LOG_FILE"

"$PYTHON_BIN" -m scripts.evaluate_fixed_config \
    --dataset "$DATASET" --config "$CONFIG_JSON" \
    --cuda "$CUDA_ID" --epoch "$EPOCHS" --patience "$PATIENCE" \
    --output-dir "$OUTPUT_DIR" "$@" 2>&1 | tee "$LOG_FILE"
