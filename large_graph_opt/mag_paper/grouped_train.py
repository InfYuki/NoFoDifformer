"""A shared nonharmonic encoder with one learned spectral response per hidden channel group."""

import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.mag import train as base
from large_graph_opt.mag_paper import attention_train, polynomial_train as poly, sampled, train as paper


def build(cfg, inputs, device):
    groups = cfg["spectral_groups"]
    if groups not in (1, 4, 8) or cfg["width"] % groups:
        raise ValueError("Spectral groups must be 1, 4 or 8 and divide the hidden width")
    if cfg["input_encoder"] != "linear":
        raise ValueError("Polynomial propagation requires the original affine input encoder")
    net = attention_train.adapt(paper.build(cfg, inputs, device), cfg)
    if groups > 1:
        # Repeat the single initialized readout without consuming another RNG draw.
        net.alpha.weight = torch.nn.Parameter(net.alpha.weight.detach().repeat(groups, 1))
        net.alpha.out_features = groups
    return net


def coefficients(net, grid):
    if net.alpha.out_features == 1:
        return poly.coefficients(net, grid).unsqueeze(0)
    points, transform = grid
    responses = net.alpha(torch.cat(net.eig_encoder(points), dim=1))
    return (transform @ responses).T.contiguous()


def filter_rows(net, coeff, terms):
    groups = coeff.shape[0]
    if groups == 1:
        return poly.filter_rows(net, coeff[0], terms)
    # Each row of coeff filters the same [X,1] with a different response.
    # The matching block of the original output channels uses that group's
    # filtered features and its filtered constant for the affine bias.
    weighted = torch.matmul(coeff, terms.to(dtype=coeff.dtype))
    width = net.linear_encoder.out_features
    weights = net.linear_encoder.weight.reshape(groups, width // groups, -1)
    bias = net.linear_encoder.bias.reshape(1, groups, width // groups)
    channels = torch.bmm(weighted[:, :, :-1].transpose(0, 1).contiguous(),
                         weights.transpose(1, 2).contiguous()).transpose(0, 1)
    return (channels + weighted[:, :, -1:] * bias).reshape(len(terms), width)


@torch.no_grad()
def evaluate(net, x, bank, grid, split, block):
    net.eval()
    coeff = coefficients(net, grid)
    filtered = x.new_empty((len(x), net.linear_encoder.out_features))
    for start in range(0, len(x), block):
        rows = slice(start, min(start + block, len(x)))
        filtered[rows] = filter_rows(net, coeff, bank[rows])
    nodes, targets = split
    output = poly.logits(net, x, filtered, nodes, len(x))
    loss = F.cross_entropy(output, targets).item()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite full-graph evaluation loss")
    pred = output.argmax(1)
    hits = int(pred.eq(targets).sum().item())
    return dict(hits=hits, count=len(nodes), accuracy=hits / len(nodes), loss=loss), pred.cpu().numpy().astype(np.int32)


def fit(args, cfg, net, x, bank, grid, training, validation, identity):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", cfg)
    base.write_json(out / "inputs.json", identity)
    nodes, y = (t.cpu().numpy() for t in training)
    official = np.full(len(x), -1, np.int64)
    official[nodes] = y
    optimizer = torch.optim.Adam(base.optimizer_groups(net, cfg["decay"]), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    batches = math.ceil(len(x) / cfg["batch_size"])
    start = time.monotonic()
    best, best_epoch, steps = -1, 0, 0
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["epoch", "optimizer_steps", "train_items", "entities_visited", "train_loss", "valid_loss",
                  "valid_hits", "valid_count", "valid_accuracy", "seconds", "elapsed_seconds", *base.resources(x.device)]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            net.train()
            total = x.new_zeros(())
            seen = 0
            for batch in np.array_split(rng.permutation(len(x)), batches):
                positions = np.flatnonzero(official[batch] >= 0)
                if not len(positions):
                    continue
                ids = torch.as_tensor(batch, dtype=torch.long, device=x.device)
                target_rows = torch.as_tensor(positions, dtype=torch.long, device=x.device)
                labels = torch.as_tensor(official[batch[positions]], dtype=torch.long, device=x.device)
                optimizer.zero_grad(set_to_none=True)
                coeff = coefficients(net, grid)
                filtered = filter_rows(net, coeff, bank.index_select(0, ids))
                output = poly.logits(net, x.index_select(0, ids), filtered, target_rows, len(x))
                loss = F.cross_entropy(output, labels)
                loss.backward()
                if steps == 0:
                    grads = {k: p.grad.norm().item() for k, p in net.named_parameters() if p.grad is not None}
                    base.write_json(out / "first_step_gradients.json", grads)
                optimizer.step()
                total += loss.detach() * len(positions)
                steps += 1
                seen += len(positions)
            train_loss = total.item() / len(nodes)
            if seen != len(nodes) or not math.isfinite(train_loss):
                raise ValueError("Training label coverage or loss failed")
            val, pred = evaluate(net, x, bank, grid, validation, cfg["eval_block"])
            if val["hits"] > best:
                best, best_epoch = val["hits"], epoch
                tmp = out / "best.pt.tmp"
                state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                torch.save(dict(state=state, epoch=epoch, config=cfg, valid=val), tmp)
                os.replace(tmp, out / "best.pt")
                sampled.save_array(out / "valid_predictions.npy", pred)
            memory = base.resources(x.device)
            now = time.monotonic()
            row = dict(epoch=epoch, optimizer_steps=steps, train_items=seen, entities_visited=len(x),
                       train_loss=train_loss, valid_loss=val["loss"], valid_hits=val["hits"], valid_count=val["count"],
                       valid_accuracy=val["accuracy"], seconds=now-tick, elapsed_seconds=now-start, **memory)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(seed=cfg["seed"], epochs=epoch, optimizer_steps=steps, epoch_best=best_epoch,
                  validation_hits=best, validation_count=val["count"], validation=best/val["count"],
                  selection="Largest full-graph validation hits; earliest tie", train_count=seen, entity_count=len(x),
                  rank=None, chebyshev_order=cfg["order"], device=str(x.device), elapsed_seconds=now-start,
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad), **memory)
    base.write_json(out / "result.json", result)
    lock = dict(epoch=best_epoch, validation_hits=best, validation_count=val["count"],
                checkpoint_sha256=base.digest(out / "best.pt"), inputs_sha256=base.digest(out / "inputs.json"),
                result_sha256=base.digest(out / "result.json"), config_sha256=base.digest(out / "config.json"),
                validation_predictions_sha256=base.digest(out / "valid_predictions.npy"))
    base.write_json(out / "lock.json", lock)
    print(json.dumps(result, allow_nan=False), flush=True)


def run(args):
    if args.action == "train":
        if args.out.exists():
            raise FileExistsError(args.out)
        cfg = {k: v for k, v in vars(args).items() if k not in ("action", "out", "data", "bank", "device")}
        if cfg["depth"] != 1 or cfg["feature_dropout"] != 0:
            raise ValueError("Precomputed affine polynomial propagation requires depth=1 and feature_dropout=0")
        dims = ("width", "heads", "k", "dim", "num_layers", "num_freq", "epochs", "patience", "batch_size", "eval_block")
        if (min(cfg[k] for k in dims) < 1 or cfg["dim"] % 2 or cfg["width"] < cfg["heads"]
                or cfg["quadrature"] <= cfg["order"] or not 0 <= cfg["seed"] < 2**32
                or not 0 < cfg["omega"] < math.inf or not 0 <= cfg["delta_min"] < math.inf
                or not 0 < cfg["lr"] < math.inf or not 0 <= cfg["decay"] < math.inf
                or any(not 0 <= cfg[k] < 1 for k in ("dropout", "prop_dropout"))):
            raise ValueError("Invalid model, quadrature or training settings")
        cfg.update(architecture="original", input_encoder="linear", view="full", quadratic=False,
                   train_sampling="Uniform full-entity permutation, N/B correction for sampled attention only",
                   spectral_operator="Gauss-Chebyshev truncation of alpha(eig_encoder) on full graph, including bias")
    else:
        ckpt, lock = paper.load_locked(args.out)
        cfg = ckpt["config"]
    meta = paper.read(args.data / "metadata.json")
    if (meta["dataset"], meta["split"], meta["num_classes"], meta["offsets"]["paper"]) != ("ogbn-mag", "time", 349, 0):
        raise ValueError("Expected the official MAG time split with papers first")
    if any(k in meta for k in ("supervision", "typed_classes", "class_tokens", "distillation", "temporal")):
        raise ValueError("Expected attribute-only paper features")
    device = base.resolve_device(args.device)
    base.seed_everything(cfg["seed"], device)
    x = base.tensor(args.data / "full" / "x.npy", device)
    if x.shape != (sum(meta["num_nodes_by_type"].values()), meta["feature_width"]) or x.dtype != torch.float32:
        raise ValueError("Invalid full-entity features")
    net = build(cfg, x.shape[1], device)
    bank, identity = poly.load_inputs(args, cfg, meta, net, x)
    identity.update(polynomial_trainer_sha256=identity["train_source_sha256"],
                    attention_trainer_sha256=base.digest(Path(attention_train.__file__)),
                    train_source_sha256=base.digest(Path(__file__)), spectral_groups=cfg["spectral_groups"],
                    attention=cfg["attention"], input_encoder=cfg["input_encoder"])
    grid = poly.quadrature(cfg["order"], cfg["quadrature"], cfg["half_lambda"], x)
    valid = base.load_split(args.data, "valid", meta, device)
    if args.action == "train":
        return fit(args, cfg, net, x, bank, grid, base.load_split(args.data, "train", meta, device), valid, identity)
    if identity != paper.read(args.out / "inputs.json"):
        raise ValueError("Frozen model source, graph, polynomial cache or inputs differ")
    net.load_state_dict(ckpt["state"], strict=True)
    replay, pred = evaluate(net, x, bank, grid, valid, cfg["eval_block"])
    if replay["hits"] != lock["validation_hits"] or not np.array_equal(pred, np.load(args.out / "valid_predictions.npy")):
        raise ValueError("Full-graph validation predictions failed exact replay")
    test = base.load_split(args.data, "test", meta, device)
    result, pred = evaluate(net, x, bank, grid, test, cfg["eval_block"])
    path = args.out / "test_predictions.npy"
    sampled.save_array(path, pred)
    result.update(epoch=lock["epoch"], split="test", checkpoint_sha256=lock["checkpoint_sha256"],
                  validation_replay=replay, predictions_sha256=base.digest(path), test_inputs=meta["splits"]["test"],
                  lock_sha256=base.digest(args.out / "lock.json"), **base.resources(device))
    base.write_json(args.out / "test.json", result)
    print(json.dumps(result), flush=True)


def parser():
    p = poly.parser()
    p.description = __doc__
    p.add_argument("--spectral-groups", choices=(1, 4, 8), type=int, default=1)
    p.add_argument("--attention", choices=("original", "signed", "positive"), default="original")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
