"""Device selection for single-device, full-graph NoFoDifformer training."""

from contextlib import contextmanager
import importlib
import random

import numpy as np
import torch


def add_device_arguments(parser):
    parser.add_argument("--device", help="Training device: cpu, cuda:N or npu:N. Overrides --cuda.")
    parser.add_argument("--cuda", type=int, default=0,
                        help="Legacy CUDA index (default: 0); a negative index selects CPU.")


def device_spec(args):
    explicit = getattr(args, "device", None)
    if explicit is not None:
        return explicit
    return "cpu" if args.cuda < 0 else f"cuda:{args.cuda}"


def device_from_args(args):
    return resolve_device(device_spec(args))


def accelerator_backend(device):
    kind = str(device).partition(":")[0]
    if kind == "cpu":
        return None
    if kind == "cuda":
        return torch.cuda
    if kind == "npu":
        # Older installations require explicit registration before torch.device("npu").
        try:
            return importlib.import_module("torch_npu").npu
        except ModuleNotFoundError as exc:
            if exc.name != "torch_npu":
                raise
            raise RuntimeError("An NPU was requested. Install torch_npu matching PyTorch and CANN.") from exc
    raise ValueError(f"Unsupported training device {device!r}; choose cpu, cuda:N or npu:N")


def resolve_device(spec):
    backend = accelerator_backend(spec)
    device = torch.device(spec)
    if backend is None:
        return torch.device("cpu")
    if not backend.is_available():
        raise RuntimeError(f"Requested {device.type} backend is unavailable")
    device = torch.device(device.type, 0 if device.index is None else device.index)
    backend.set_device(device)
    return device


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed also dispatches to other registered accelerator backends.
    torch.default_generator.manual_seed(seed)
    backend = accelerator_backend(device)
    if backend is not None:
        with backend.device(device):
            backend.manual_seed(seed)


@contextmanager
def full_precision_matmul(device):
    """Protect the output filter's small row-mass threshold, then restore the backbone policy."""
    if device.type == "npu":
        settings, flag = accelerator_backend(device).matmul, "allow_hf32"
    elif device.type == "cuda":
        settings, flag = torch.backends.cuda.matmul, "allow_tf32"
    else:
        yield
        return
    previous = getattr(settings, flag)
    try:
        setattr(settings, flag, False)
        yield
    finally:
        setattr(settings, flag, previous)
