#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MASTER_ADDR:?set MASTER_ADDR to the first host's reachable IP}"
: "${HOST_IF_IP:?set HOST_IF_IP to this host's communication IP}"
rank=${1:?node rank 0 or 1}; mode=${2:?check-cpu, check-hccl or train}
shift 2
[[ "$rank" =~ ^[01]$ ]] || { echo "node rank must be 0 or 1" >&2; exit 2; }
export HCCL_IF_IP="$HOST_IF_IP"
case "$mode" in
  check-cpu) export TORCH_DEVICE_BACKEND_AUTOLOAD=0; target=(scripts.check_collective --backend gloo) ;;
  check-hccl) target=(scripts.check_collective --backend hccl) ;;
  train) target=(scripts.distributed_official --backend hccl) ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
exec torchrun --nnodes=2 --node_rank="$rank" --nproc_per_node="${NPROC_PER_NODE:-1}" \
  --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}" --local_addr="$HOST_IF_IP" \
  --module "${target[@]}" "$@"
