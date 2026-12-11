"""Two-rank node-sharding check for the original NoFoDifformer.

Launch one process per host with RANK, WORLD_SIZE=2, MASTER_ADDR and
MASTER_PORT set. When piped to python -B -, include the source root containing
models/model_DTGFKAN.py on PYTHONPATH. Results are printed by rank zero.
Use PROBE_BACKEND=hccl and LOCAL_RANK for NPU FP32 with a CPU FP32 reference.
Set PROBE_REFERENCE=npu to run the full-graph reference on rank zero's NPU.
PROBE_STRICT_FP32=1 requests must_keep_origin_dtype from the Ascend runtime.
PROBE_MODE=collective runs only two all-reduces, with any world size.
"""

from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_reduce
from torch.nn import functional as F

if __file__ != "<stdin>":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model_DTGFKAN import GrokFormer_KAN


NODES, FEATURES, CLASSES = 17, 7, 4


def fixture():
    # A weighted path with a unique normalized-Laplacian spectrum.
    adj = torch.zeros(NODES, NODES)
    idx = torch.arange(NODES - 1)
    adj[idx, idx + 1] = torch.linspace(0.5, 1.5, NODES - 1)
    adj = adj + adj.T
    inv = adj.sum(1).rsqrt()
    e, u = torch.linalg.eigh(torch.eye(NODES) - inv[:, None] * adj * inv)
    x = torch.randn(NODES, FEATURES, generator=torch.Generator().manual_seed(923))
    return e, u, x


def scatter_rows(table, width, block):
    # Gloo scatter expects equally sized messages. Rank one removes its padding.
    receive = torch.empty(block, width)
    pieces = None
    if dist.get_rank() == 0:
        padded = F.pad(table, (0, 0, 0, block * dist.get_world_size() - NODES))
        pieces = list(padded.contiguous().split(block))
    dist.scatter(receive, pieces, src=0)
    return receive


def sharded_forward(net, e, u, x, group):
    # In the original MHA the two calls to att_dropout take the local K^T V
    # moments as inputs. Reducing here preserves the original Q/K/V, signed
    # difference, normalization, gate and FFN. all_reduce also sums adjoints.
    def sum_moment(module, inputs):
        return (all_reduce(inputs[0].contiguous(), group=group),)

    handle = net.mha.att_dropout.register_forward_pre_hook(sum_moment)
    try:
        h = net.feat_dp2(net.feat_encoder(net.feat_dp1(x)))
        response = net.alpha(torch.cat(net.eig_encoder(e), dim=1))
        for layer in range(net.nlayer):
            projected = all_reduce((u.T @ h).contiguous(), group=group)
            spectral = u @ (response * projected)
            h = net.transformer_encoder(h, net.prop_dropout(spectral), layer)
        return h
    finally:
        handle.remove()


def targets(rows):
    return (3 * rows + 1) % CLASSES, rows % 3 != 1


@torch.no_grad()
def sgd_step(net, lr):
    # Plain SGD without momentum or weight decay. An explicit tensor
    # update bypasses optimizer dispatch hooks installed by torch_npu.
    for param in net.parameters():
        if param.grad is not None:
            param.add_(param.grad, alpha=-lr)


def train_reference(net, e, u, x):
    logits = net(e, u, x)
    labels, train = targets(torch.arange(NODES))
    train_ids = train.nonzero(as_tuple=True)[0].to(logits.device)
    loss = F.cross_entropy(logits.index_select(0, train_ids), labels[train].to(logits.device),
                           reduction="sum") / len(train_ids)
    loss.backward()
    sgd_step(net, lr=0.05)
    return logits.detach().cpu(), loss.item()


def check(results, reference, logits, loss, backend):
    atol, rtol = (1e-8, 1e-6) if backend == "gloo" else (1e-4, 1e-3)
    errors = {}
    failures = []

    def compare(kind, name, actual, expected):
        diff = (actual - expected).abs().max().item()
        errors[kind] = max(errors.get(kind, 0.), diff)
        if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
            failures.append(f"{kind}/{name}")

    compare("logits", "all_rows", torch.cat([r["logits"] for r in results]), logits)
    compare("loss", "training_rows", torch.tensor(sum(r["loss"] for r in results)), torch.tensor(loss))
    active = {k: p for k, p in reference.named_parameters() if p.grad is not None}
    frequency = {k for k in active if k.startswith(("eig_encoder.freq_deltas_", "eig_encoder.freq_bias_"))}
    if not frequency or any(active[k].grad.norm().item() == 0 for k in frequency):
        failures.append("inactive frequency parameters")
    for rank, row in enumerate(results):
        if active.keys() != row["grads"].keys():
            failures.append(f"rank{rank}/active parameters")
        for name, param in active.items():
            if name not in row["grads"]:
                continue
            grad = row["grads"][name]
            compare("gradient", name, grad, param.grad)
            if name in frequency:
                compare("frequency_gradient", name, grad, param.grad)
                if grad.norm().item() == 0:
                    failures.append(f"rank{rank}/{name}/zero gradient")
            compare("updated_parameter", name, row["updated"][name], param.detach())
    return {
        "pass": not failures, "failures": failures, "max_absolute_errors": errors,
        "active_parameter_tensors": len(active), "atol": atol, "rtol": rtol,
        "reference_frequency_gradient_norms": {k: active[k].grad.norm().item() for k in sorted(frequency)},
        "ranks": [{k: r[k] for k in ("host", "rank", "device", "rows", "training_rows")} for r in results],
        "fixture": "17-node weighted path, complete eigensystem", "layers": 2,
        "backend": backend, "control_backend": dist.get_backend(),
        "dtype": str(logits.dtype),
    }


def run(device, group, reference_device, strict_fp32):
    rank, size = dist.get_rank(), dist.get_world_size()
    if size != 2:
        raise ValueError("Run with WORLD_SIZE=2")
    backend = dist.get_backend(group)
    torch.set_default_dtype(torch.float64 if backend == "gloo" else torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(731)
    model = GrokFormer_KAN(nclass=CLASSES, nfeat=FEATURES, nlayer=2, hidden_dim=8,
                           dim=8, nheads=2, k=3, num_freq=4, norm="none")
    for param in model.parameters():
        dist.broadcast(param.detach(), src=0)

    block = (NODES + size - 1) // size
    rows = torch.arange(rank * block, min((rank + 1) * block, NODES))
    e, u, x = fixture() if rank == 0 else (torch.empty(NODES), None, None)
    # eigh eigenvalues can be strided on some backends. Explicitly send dense buffers.
    e = e.contiguous()
    dist.broadcast(e, src=0)
    local_u = scatter_rows(u, NODES, block)[:len(rows)]
    local_x = scatter_rows(x, FEATURES, block)[:len(rows)]
    if rank == 0:
        reference = deepcopy(model).to(reference_device)
        reference_logits, reference_loss = train_reference(
            reference, e.to(reference_device), u.contiguous().to(reference_device), x.to(reference_device))
        reference.cpu()  # Bring the updated parameters and their gradients back for comparison.
        del u, x

    model = model.to(device)
    logits = sharded_forward(model, e.to(device), local_u.to(device), local_x.to(device), group)
    labels, train = targets(rows)
    count = train.sum()
    global_count = count.clone()
    dist.all_reduce(global_count)
    train_ids = torch.nonzero(train, as_tuple=True)[0].to(device)
    loss = F.cross_entropy(logits.index_select(0, train_ids), labels[train].to(device),
                           reduction="sum") / global_count.item()
    loss.backward()
    active = {k: p for k, p in model.named_parameters() if p.grad is not None}
    # Each rank backpropagated its local sum/global_count. Sum corresponding
    # replicated parameter derivatives once, without DDP's default averaging.
    gradient = torch.cat([p.grad.reshape(-1) for p in active.values()])
    dist.all_reduce(gradient, group=group)
    offset = 0
    for param in active.values():
        length = param.numel()
        param.grad.copy_(gradient[offset:offset + length].view_as(param))
        offset += length
    sgd_step(model, lr=0.05)
    result = {
        "rank": rank, "host": socket.gethostname(), "rows": len(rows), "training_rows": count.item(),
        "device": str(device), "logits": logits.detach().cpu(), "loss": loss.item(),
        "grads": {k: p.grad.cpu() for k, p in active.items()},
        "updated": {k: p.detach().cpu() for k, p in active.items()},
    }
    gathered = [None] * size if rank == 0 else None
    dist.gather_object(result, gathered, dst=0)
    passed = torch.zeros(1, dtype=torch.int)
    if rank == 0:
        report = check(gathered, reference, reference_logits, reference_loss, backend)
        report.update(reference_device=str(reference_device), strict_fp32=strict_fp32)
        print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
        passed.fill_(int(report["pass"]))
    dist.broadcast(passed, src=0)
    if not passed.item():
        raise RuntimeError("Node-sharding equivalence check failed")


def check_collective(device):
    rank, size = dist.get_rank(), dist.get_world_size()
    expected = size * (size + 1) // 2
    sizes = [1, 262144]
    for length in sizes:
        value = torch.full((length,), float(rank + 1), device=device, dtype=torch.float32)
        dist.all_reduce(value)
        if not value.cpu().eq(expected).all().item():
            raise ValueError(f"Unexpected sum on rank {rank} for {length} elements")
    print(json.dumps({"pass": True, "mode": "collective", "backend": dist.get_backend(),
                      "world_size": size, "rank": rank, "host": socket.gethostname(),
                      "device": str(device), "dtype": "float32", "elements": sizes,
                      "expected_sum_per_element": expected}), flush=True)


def main():
    backend = os.environ.get("PROBE_BACKEND", "gloo")
    mode = os.environ.get("PROBE_MODE", "model")
    ref = os.environ.get("PROBE_REFERENCE", "cpu")
    strict = os.environ.get("PROBE_STRICT_FP32", "0")
    if backend not in ("gloo", "hccl") or mode not in ("model", "collective"):
        raise ValueError("Use gloo or hccl, and model or collective")
    if ref not in ("cpu", "npu") or strict not in ("0", "1"):
        raise ValueError("Use PROBE_REFERENCE=cpu or npu and PROBE_STRICT_FP32=0 or 1")
    if backend != "hccl" and (ref == "npu" or strict == "1"):
        raise ValueError("NPU reference and strict FP32 mode require HCCL")
    device = torch.device("cpu")
    if backend == "hccl":
        import torch_npu  # Register Ascend device and HCCL backend.
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
        if strict == "1":
            torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
        if hasattr(torch.npu, "matmul") and hasattr(torch.npu.matmul, "allow_hf32"):
            torch.npu.matmul.allow_hf32 = False

    # In model mode the default Gloo group carries CPU fixtures and evidence.
    # Every full-graph moment, its adjoint and the reduced parameter gradient
    # travel over the explicit compute group on the selected device.
    timeout = timedelta(seconds=300 if backend == "hccl" else 90)
    dist.init_process_group(backend if mode == "collective" else "gloo", timeout=timeout)
    try:
        if mode == "collective":
            check_collective(device)
        else:
            group = dist.group.WORLD
            if backend == "hccl":
                group = dist.new_group(backend="hccl", timeout=timeout)
            try:
                run(device, group, device if ref == "npu" else torch.device("cpu"), strict == "1")
            finally:
                if backend == "hccl":
                    dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
