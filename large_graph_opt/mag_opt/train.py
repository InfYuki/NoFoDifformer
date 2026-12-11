"""Train MAG paper minibatches, freeze the selected runs, then replay official test."""

import argparse
from contextlib import nullcontext
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, record):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def open_array(directory, name, expected_sha):
    path = directory / name
    if digest(path) != expected_sha:
        raise ValueError(f"File differs from its recorded SHA-256: {path}")
    return np.load(path, mmap_mode="c", allow_pickle=False)


def device_setup(name, seed):
    if name.startswith("npu"):
        import torch_npu  # Registers the torch.npu device.

        torch.npu.set_device(name)
    device = torch.device(name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type in ("cuda", "npu"):
        getattr(torch, device.type).manual_seed_all(seed)
    return device


def model_module():
    if __package__:
        from . import model
    else:
        import model
    return model


def read_metadata(args):
    data = read_json(args.cache / "metadata.json")
    feat = read_json(args.features / "metadata.json")
    if (data["dataset"], data["split"], data["num_classes"]) != ("ogbn-mag", "time", 349):
        raise ValueError("Expected the official ogbn-mag venue prediction task")
    if feat["input_sha256"]["train.npy"] != data["splits"]["train"]["ids_sha256"]:
        raise ValueError("Feature normalization uses a different training split")
    if feat["input_sha256"]["metadata.json"] != digest(args.cache / "metadata.json"):
        raise ValueError("Feature cache was built from a different source dataset")
    return data, feat


def config_from_args(args, feat):
    cfg = {k: v for k, v in vars(args).items()
           if k not in {"action", "cache", "features", "out", "device"}}
    if args.tokens:
        tokens = args.tokens.split(",")
    elif args.family == "mlp_x":
        tokens = ["x"]
    else:
        tokens = list(feat["tokens"])
    if (tokens[0] != "x" or len(set(tokens)) != len(tokens)
            or any(t not in feat["tokens"] for t in tokens)):
        raise ValueError("Expected distinct cached tokens starting with x")
    if args.family == "mlp_x" and tokens != ["x"]:
        raise ValueError("mlp_x requires the single x token")
    if args.family in ("mlp_rel", "mlp_x") and args.spectrum != "none":
        raise ValueError("The MLP baselines require --spectrum none")
    cfg["tokens"] = tokens
    available = int(feat["order"])
    order = available if args.cheb_order is None else args.cheb_order
    if not int(args.spectrum != "none") <= order <= available:
        raise ValueError("Requested Chebyshev order exceeds the feature cache")
    cfg["cheb_order"] = order
    if min(args.batch_size, args.epochs, args.patience, args.hidden, args.depth, args.heads,
           args.num_freq, args.k, args.spectral_scales) <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError("Invalid model dimensions, training budget, batch size or seed")
    if not 0 <= args.warmup_epochs < args.epochs:
        raise ValueError("Warmup must be shorter than training")
    if not (0 < args.lr and math.isfinite(args.lr) and 0 <= args.weight_decay and math.isfinite(args.weight_decay)):
        raise ValueError("Invalid optimizer settings")
    if not all(0 <= p < 1 for p in (args.dropout, args.input_dropout, args.label_smoothing)):
        raise ValueError("Dropout and label smoothing must be in [0, 1)")
    return cfg


def load_split(args, name, data, device):
    split = data["splits"][name]
    ids = open_array(args.cache, name + ".npy", split["ids_sha256"]).reshape(-1)
    labels = open_array(args.cache, "y_" + name + ".npy", split["labels_sha256"]).reshape(-1)
    n = data["num_nodes_by_type"]["paper"]
    if (ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu" or len(ids) == 0 or
            len(ids) != split["count"] or len(labels) != len(ids) or ids.min() < 0 or ids.max() >= n
            or labels.min() < 0 or labels.max() >= data["num_classes"] or np.unique(ids).size != len(ids)):
        raise ValueError(f"Invalid paper IDs or venue labels in {name}")
    return tuple(torch.as_tensor(x, dtype=torch.long, device=device) for x in (ids, labels))


def load_tables(args, cfg, data, feat, device):
    # Only one small staging block per host transfer. Both tables stay in FP16
    # on this chip; gather returns only the current batch for model computation.
    n = data["num_nodes_by_type"]["paper"]
    d = data["feature_width"]
    arrays = []
    for token in cfg["tokens"]:
        filename = token + ".npy"
        arr = open_array(args.features, filename, feat["sha256"][filename])
        if arr.shape != (n, d) or arr.dtype != np.float16:
            raise ValueError(f"Invalid token {filename}, expected FP16 [{n},{d}]")
        arrays.append(arr)
    relations = torch.empty((n, len(arrays), d), dtype=torch.float16, device=device)
    block = 8192
    for start in range(0, n, block):
        rows = slice(start, min(start + block, n))
        part = np.stack([arr[rows] for arr in arrays], axis=1)
        relations[rows].copy_(torch.from_numpy(part))
    cheb = None
    if cfg["spectrum"] != "none":
        arr = open_array(args.features, "cheb.npy", feat["sha256"]["cheb.npy"])
        if arr.shape != (n, int(feat["order"]) + 1, int(feat["width"])) or arr.dtype != np.float16:
            raise ValueError("Unexpected Chebyshev table shape or dtype")
        modes = cfg["cheb_order"] + 1
        cheb = torch.empty((n, modes, arr.shape[2]), dtype=torch.float16, device=device)
        for start in range(0, n, block):
            rows = slice(start, min(start + block, n))
            cheb[rows].copy_(torch.from_numpy(np.ascontiguousarray(arr[rows, :modes])))
    return relations, cheb


def build(cfg, data, feat, device):
    keys = ("family", "spectrum", "cheb_order", "hidden", "depth", "heads", "dropout", "input_dropout",
            "k", "num_freq", "spectral_scales", "half_lambda")
    return model_module().MagModel(len(cfg["tokens"]), data["feature_width"], data["num_classes"],
                                   cheb_dim=int(feat["width"]), **{k: cfg[k] for k in keys}).to(device)


def forward(net, tables, ids, cfg):
    rel, cheb = tables
    context = (torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16)
               if cfg["precision"] == "bf16" else nullcontext())
    with context:
        logits = net(rel.index_select(0, ids), None if cheb is None else cheb.index_select(0, ids))
    return logits.float()


@torch.no_grad()
def evaluate(net, tables, split, cfg):
    net.eval()
    rows, labels = split
    predictions = torch.empty_like(labels)
    total = torch.zeros((), device=labels.device)
    batch = cfg["batch_size"]
    for start in range(0, len(rows), batch):
        section = slice(start, min(start + batch, len(rows)))
        logits = forward(net, tables, rows[section], cfg)
        total += F.cross_entropy(logits, labels[section], reduction="sum")
        predictions[section] = logits.argmax(1)
    hits = int(predictions.eq(labels).sum().item())
    loss = total.item() / len(labels)
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    return dict(hits=hits, count=len(labels), accuracy=hits / len(labels), loss=loss), predictions


def save_predictions(path, predictions):
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as stream:
        np.save(stream, predictions.cpu().numpy().astype(np.int32), allow_pickle=False)
    os.replace(tmp, path)


def epoch_lr(cfg, epoch):
    warm = cfg["warmup_epochs"]
    if epoch <= warm:
        return cfg["lr"] * epoch / warm
    if cfg["schedule"] == "constant":
        return cfg["lr"]
    fraction = (epoch - warm - 1) / max(cfg["epochs"] - warm - 1, 1)
    return cfg["lr"] * (.05 + .95 * .5 * (1 + math.cos(math.pi * fraction)))


def memory(device):
    if device.type in ("npu", "cuda"):
        backend = getattr(torch, device.type)
        return dict(peak_allocated_bytes=int(backend.max_memory_allocated(device)),
                    peak_reserved_bytes=int(backend.max_memory_reserved(device)))
    return dict(peak_allocated_bytes=None, peak_reserved_bytes=None)


def train(args, cfg, net, tables, train_set, valid_set, identity, device):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    write_json(out / "inputs.json", identity)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rows, labels = train_set
    # Permute positions, not the feature tables. Identical seeds and training
    # subsets get identical minibatches, independently of the model's dropout.
    shuffle = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    start = time.monotonic()
    best_hits, best_epoch, steps = -1, 0, 0
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        keys = ["epoch", "optimizer_steps", "lr", "train_count", "train_loss", "valid_loss",
                "valid_hits", "valid_count", "valid_accuracy", "seconds", "elapsed_seconds"]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            net.train()
            lr = epoch_lr(cfg, epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            order = torch.randperm(len(rows), generator=shuffle).to(device)
            total = torch.zeros((), device=device)
            for positions in order.split(cfg["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                logits = forward(net, tables, rows.index_select(0, positions), cfg)
                loss = F.cross_entropy(logits, labels.index_select(0, positions),
                                       label_smoothing=cfg["label_smoothing"])
                loss.backward()
                if steps == 0:
                    grads = {name: float(param.grad.detach().float().norm().item())
                             for name, param in net.named_parameters() if param.grad is not None}
                    write_json(out / "first_step_gradients.json", grads)
                optimizer.step()
                total += loss.detach() * len(positions)
                steps += 1
            train_loss = total.item() / len(rows)
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"Nonfinite training loss in epoch {epoch}")
            val, preds = evaluate(net, tables, valid_set, cfg)
            if val["hits"] > best_hits:
                best_epoch, best_hits = epoch, val["hits"]
                state = {name: p.detach().cpu() for name, p in net.state_dict().items()}
                tmp = out / "best.pt.tmp"
                torch.save(dict(state=state, epoch=epoch, valid=val, config=cfg), tmp)
                os.replace(tmp, out / "best.pt")
                save_predictions(out / "valid_predictions.npy", preds)
            now = time.monotonic()
            row = dict(epoch=epoch, optimizer_steps=steps, lr=lr, train_count=len(rows),
                       train_loss=train_loss, valid_loss=val["loss"], valid_hits=val["hits"],
                       valid_count=val["count"], valid_accuracy=val["accuracy"], seconds=now - tick,
                       elapsed_seconds=now - start)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(seed=cfg["seed"], family=cfg["family"], spectrum=cfg["spectrum"], epochs=epoch,
                  epoch_best=best_epoch, validation_hits=best_hits, validation_count=val["count"],
                  validation=best_hits / val["count"], selection="largest validation hits; earliest tied epoch",
                  optimizer_steps=steps, train_count=len(rows), elapsed_seconds=now - start, device=str(device),
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  resident_feature_bytes=sum(t.numel() * t.element_size() for t in tables if t is not None),
                  torch_version=str(torch.__version__), **memory(device))
    write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)


def fingerprints(out):
    return {name: digest(out / name) for name in
            ("best.pt", "config.json", "inputs.json", "result.json", "valid_predictions.npy")}


def lock_runs(args):
    entries = []
    for run in args.runs:
        result = read_json(run / "result.json")
        entries.append(dict(run=run.name, seed=result["seed"], epoch=result["epoch_best"],
                            validation_hits=result["validation_hits"], files=fingerprints(run)))
    if len({entry["files"]["best.pt"] for entry in entries}) != len(entries):
        raise ValueError("The lock contains a duplicate checkpoint")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(checkpoints=entries), stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(args):
    if args.action == "lock":
        return lock_runs(args)
    out = args.out
    if args.action == "test":
        files = fingerprints(out)
        matches = [entry for entry in read_json(args.lock)["checkpoints"] if entry["files"] == files]
        if len(matches) != 1:
            raise ValueError("Run or validation artifact differs from the selection lock")
        cfg = read_json(out / "config.json")
    elif out.exists():
        raise FileExistsError(f"Training requires a fresh run directory: {out}")
    data, feat = read_metadata(args)
    if args.action == "train":
        cfg = config_from_args(args, feat)
    identity = dict(cache_metadata_sha256=digest(args.cache / "metadata.json"),
                    feature_metadata_sha256=digest(args.features / "metadata.json"),
                    model_sha256=digest(Path(model_module().__file__)), trainer_sha256=digest(Path(__file__)),
                    encoder_sha256=digest(Path(inspect.getfile(model_module().MultiLayerParamNonHarmonicEncoding))),
                    graph=feat["graph"], tokens=cfg["tokens"], cheb_order=cfg["cheb_order"])
    if args.action == "test" and identity != read_json(out / "inputs.json"):
        raise ValueError("Model source, data or features differ from the training run")
    device = device_setup(args.device, cfg["seed"])
    tables = load_tables(args, cfg, data, feat, device)
    net = build(cfg, data, feat, device)
    valid_set = load_split(args, "valid", data, device)
    if args.action == "train":
        training = load_split(args, "train", data, device)
        return train(args, cfg, net, tables, training, valid_set, identity, device)
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    if ckpt["config"] != cfg or ckpt["epoch"] != matches[0]["epoch"]:
        raise ValueError("Checkpoint configuration or epoch differs from the selection lock")
    net.load_state_dict(ckpt["state"], strict=True)
    replay, pred = evaluate(net, tables, valid_set, cfg)
    if replay["hits"] != matches[0]["validation_hits"] or not np.array_equal(
            pred.cpu().numpy(), np.load(out / "valid_predictions.npy", allow_pickle=False)):
        raise ValueError("Frozen validation predictions failed replay")
    test_set = load_split(args, "test", data, device)
    val, pred = evaluate(net, tables, test_set, cfg)
    save_predictions(out / "test_predictions.npy", pred)
    result = dict(**val, seed=cfg["seed"], epoch=ckpt["epoch"], validation_replay=replay,
                  predictions_sha256=digest(out / "test_predictions.npy"), checkpoint_sha256=files["best.pt"],
                  lock_sha256=digest(args.lock), **memory(device))
    write_json(out / "test.json", result)
    print(json.dumps(result), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    train_p = commands.add_parser("train")
    test_p = commands.add_parser("test")
    lock_p = commands.add_parser("lock")
    for command in (train_p, test_p):
        command.add_argument("--cache", required=True, type=Path)
        command.add_argument("--features", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--device", default="npu:0")
    lock_p.add_argument("--out", type=Path, required=True, help="New selection lock JSON file")
    lock_p.add_argument("--runs", nargs="+", required=True, type=Path)
    test_p.add_argument("--lock", required=True, type=Path)
    train_p.add_argument("--family", choices=("mlp_x", "mlp_rel", "concat", "gated", "diff"), default="diff")
    train_p.add_argument("--spectrum", choices=("none", "fixed", "learned"), default="learned")
    train_p.add_argument("--tokens", help="Ordered, comma-separated subset, starting with x")
    train_p.add_argument("--cheb-order", type=int, help="Truncate the cached Chebyshev basis to this order")
    train_p.add_argument("--hidden", type=int, default=128)
    train_p.add_argument("--depth", type=int, default=2)
    train_p.add_argument("--heads", type=int, default=4)
    train_p.add_argument("--k", type=int, default=3)
    train_p.add_argument("--num-freq", type=int, default=8)
    train_p.add_argument("--spectral-scales", type=int, default=1)
    train_p.add_argument("--half-lambda", action=argparse.BooleanOptionalAction, default=True)
    train_p.add_argument("--dropout", type=float, default=.4)
    train_p.add_argument("--input-dropout", type=float, default=.1)
    train_p.add_argument("--epochs", type=int, default=60)
    train_p.add_argument("--patience", type=int, default=12)
    train_p.add_argument("--batch-size", type=int, default=2048)
    train_p.add_argument("--lr", type=float, default=.001)
    train_p.add_argument("--weight-decay", type=float, default=.0005)
    train_p.add_argument("--schedule", choices=("constant", "cosine"), default="cosine")
    train_p.add_argument("--warmup-epochs", type=int, default=0)
    train_p.add_argument("--label-smoothing", type=float, default=0.)
    train_p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    train_p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
