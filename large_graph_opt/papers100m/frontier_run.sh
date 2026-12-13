#!/usr/bin/env bash
# Run from inside an Ascend environment with the graph cache mounted.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
: "${DATA_ROOT:?Set DATA_ROOT to the prepared graph cache parent}"
: "${OUT:?Set OUT to a directory for new runs}"
phase=${1:?Expected dev or formal}
seed=${2:?Expected a seed}
recipe=${3:?Expected a model recipe}
tag=${4:?Expected a run tag}
shift 4
[[ $tag =~ ^[[:alnum:]_]+$ && $recipe =~ ^(base|spectral|joint|llm)$ ]] || exit 2
case "$phase:$seed" in
    dev:41|dev:43) mode=() ;;
    formal:0|formal:1|formal:2) mode=(--formal) ;;
    *) echo "Use development seeds 41/43 or formal seeds 0/1/2" >&2; exit 2 ;;
esac
for arg in "$@"; do
    case "${arg%%=*}" in
        --root|--out|--seed|--recipe|--formal) echo "Reserved launch argument: $arg" >&2; exit 2 ;;
    esac
done
rank=0
launch=(--standalone --nnodes=1)
case "${NNODES:-1}" in
    1) ;;
    2) rank=${NODE_RANK:?Set NODE_RANK on each host}
       [[ $rank =~ ^[01]$ ]] || exit 2
       launch=(--nnodes=2 --node-rank="$rank" --master-addr="${MASTER_ADDR:?Set MASTER_ADDR}" --master-port="${MASTER_PORT:-29735}") ;;
    *) exit 2 ;;
esac
dest=$OUT/${tag}_${recipe}_${phase}_${seed}
cmd=(torchrun "${launch[@]}" --nproc-per-node="${NPROC_PER_NODE:-16}" "$src/frontier_train.py"
    --root "$DATA_ROOT" --out "$dest" --seed "$seed" --recipe "$recipe" "${mode[@]}" "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
mkdir -p "$OUT"
[[ ! -e $dest ]] || { echo "Run exists: $dest" >&2; exit 1; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${cmd[@]}"
if [[ $rank == 0 ]]; then
    test -s "$dest/result.json"
    sha256sum "$dest/best.pt" > "$dest/checkpoint.sha256"
fi
