"""Verify one collective on the backend selected by the launcher."""
import argparse
import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hccl", "gloo"), required=True)
    backend = parser.parse_args().backend
    device = torch.device("cpu")
    if backend == "hccl":
        from nofo_device import resolve_device
        device = resolve_device(f"npu:{os.environ['LOCAL_RANK']}")
    dist.init_process_group(backend, timeout=timedelta(minutes=3))
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        value = torch.tensor([rank + 1], dtype=torch.int32, device=device)
        dist.all_reduce(value)
        total = value.item()
        if total != size * (size + 1) // 2:
            raise RuntimeError(f"Unexpected collective sum {total}")
        print(f"{socket.gethostname()} rank={rank}/{size} backend={backend} device={device} sum={total}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
