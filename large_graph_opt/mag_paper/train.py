"""Full-graph MAG training with configurable archived NoFoDifformer modules.

Run with the archived src directory first on PYTHONPATH, as for mag/train.py.
The propagation operator, spectral residual, differential attention, objective,
optimizer, validation rule and training loop are those of the MAG full-batch run.
"""

import csv
import inspect
import json
import math
import os
import platform
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ablations.models import init_linear
from models.nofo_multiscale import build_candidate
from large_graph_opt.mag import train as base


def parser():
    p = base.parser()
    p.description = __doc__
    p.add_argument("--architecture", choices=("band_residual", "original"), default="band_residual")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--num-freq", "--num_freq", type=int, help="Spectral frequencies (default: dim // 2)")
    p.add_argument("--num-layers", "--num_layers", type=int, default=1, help="Nonharmonic encoder layers")
    p.add_argument("--dim", type=int, default=16, help="Even spectral encoder dimension")
    p.add_argument("--omega", "--Omega", type=float, default=50.)
    p.add_argument("--delta-min", "--delta_min", type=float, default=.25)
    p.add_argument("--prop-dropout", "--prop_dropout", type=float, default=0.)
    return p


def training_config(args):
    cfg = {k: v for k, v in vars(args).items() if k not in {"action", "data", "basis", "out", "device"}}
    if cfg["num_freq"] is None:
        cfg["num_freq"] = cfg["dim"] // 2
    if cfg["architecture"] == "original":
        cfg["quadratic"] = False
    positive = ("width", "depth", "heads", "k", "num_freq", "num_layers", "dim", "edge_chunk", "epochs", "patience")
    if min(cfg[k] for k in positive) < 1 or cfg["dim"] % 2 or cfg["width"] < cfg["heads"]:
        raise ValueError("Positive dimensions and budgets, even dim, and width >= heads are required")
    if (not 0 <= cfg["seed"] < 2**32 or not 0 < cfg["omega"] < math.inf or not 0 <= cfg["delta_min"] < math.inf
            or not 0 < cfg["lr"] < math.inf or not 0 <= cfg["decay"] < math.inf
            or any(not 0 <= cfg[k] < 1 for k in ("dropout", "feature_dropout", "prop_dropout"))):
        raise ValueError("Invalid seed, spectrum, dropout or optimization setting")
    return cfg


def build(cfg, nfeatures, device):
    args = SimpleNamespace(architecture=cfg["architecture"], optimization="original", norm="layer",
                           nlayer=cfg["depth"], hidden_dim=cfg["width"], nheads=cfg["heads"],
                           k=cfg["k"], dim=cfg["dim"], num_layers=cfg["num_layers"], num_freq=cfg["num_freq"],
                           Omega=cfg["omega"], delta_min=cfg["delta_min"], weight_penalty=1e-4,
                           tran_dropout=cfg["dropout"], feat_dropout=cfg["feature_dropout"],
                           prop_dropout=cfg["prop_dropout"])
    net = base.build_training_model(args, base.NCLASS, nfeatures, device)
    if cfg["architecture"] == "original" and not hasattr(net, "linear_encoder"):
        # Archived GrokFormer_KAN.forward calls this input projection in its
        # norm='layer' branch. The archived constructor only creates classify.
        net.linear_encoder = torch.nn.Linear(nfeatures, cfg["width"]).to(device)
        net.linear_encoder.apply(init_linear)
    if cfg["architecture"] == "band_residual" and cfg["quadratic"]:
        net.quadratic_gain = torch.nn.Parameter(net.band_coeff.new_zeros(cfg["width"]))
    return net


def original_logits(net, x, e, u, nodes, checkpoint_blocks=False):
    """Archived layer-normalized forward, evaluating the last classifier only at requested rows."""
    h = net.linear_encoder(net.feat_dp1(x))
    response = net.alpha(torch.cat(net.eig_encoder(e), dim=1))
    def block(hidden, learned, layer):
        filtered = u @ (learned * (u.T @ hidden))
        return net.transformer_encoder(hidden, net.prop_dropout(filtered), layer)
    for layer in range(net.nlayer):
        if checkpoint_blocks and net.training:
            h = checkpoint(partial(block, layer=layer), h, response, use_reentrant=False, preserve_rng_state=True)
        else:
            h = block(h, response, layer)
    return net.classify(net.feat_dp2(h).index_select(0, nodes))


def train_original(args, cfg, net, forward, train, valid, identity, device):
    """Same full-batch Adam updates and earliest-best validation rule; log the original model's parameters."""
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", cfg)
    base.write_json(out / "inputs.json", identity)
    optimizer = torch.optim.Adam(base.optimizer_groups(net, cfg["decay"]), lr=cfg["lr"])
    start = time.monotonic()
    best_hits, best_epoch = -1, 0
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["epoch", "optimizer_steps", "train_loss", "valid_loss", "valid_hits", "valid_count",
                  "valid_accuracy", "seconds", "elapsed_seconds", *base.resources(device)]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            net.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(train[0]), train[1])
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite training loss on epoch {epoch}")
            loss.backward()
            if epoch == 1:
                watched = ("linear_encoder.weight", "eig_encoder.freq_deltas_layers.0", "alpha.weight",
                           "mha.linear_q1.weight", "mha.linear_q2.weight", "classify.weight")
                params = dict(net.named_parameters())
                grads = {k: float(params[k].grad.norm().item()) for k in watched}
                base.write_json(out / "first_step_gradients.json", grads)
            optimizer.step()
            net.eval()
            val = base.evaluate(forward, *valid)
            if val["hits"] > best_hits:
                best_hits, best_epoch = val["hits"], epoch
                tmp = out / "best.pt.tmp"
                state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                torch.save(dict(state=state, config=cfg, epoch=epoch, valid=val), tmp)
                os.replace(tmp, out / "best.pt")
            memory = base.resources(device)
            now = time.monotonic()
            row = dict(epoch=epoch, optimizer_steps=epoch, train_loss=value, valid_loss=val["loss"],
                       valid_hits=val["hits"], valid_count=val["count"], valid_accuracy=val["accuracy"],
                       seconds=now-tick, elapsed_seconds=now-start, **memory)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(optimizer_steps=epoch, epoch_best=best_epoch, validation_hits=best_hits,
                  validation_count=len(valid[1]), validation=best_hits / len(valid[1]),
                  selection="largest official validation hit count, earliest tie", elapsed_seconds=now-start,
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad), device=str(device),
                  torch_version=str(torch.__version__), python_version=platform.python_version(), **memory)
    base.write_json(out / "result.json", result)
    base.write_json(out / "lock.json", dict(checkpoint_sha256=base.digest(out / "best.pt"),
                                            inputs_sha256=base.digest(out / "inputs.json"),
                                            epoch=best_epoch, validation_hits=best_hits, validation_count=len(valid[1])))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(args, cfg, meta, net):
    view = args.data / cfg["view"]
    diagnostics = read(args.basis / "diagnostics.json")
    hashes = {name + "_sha256": base.digest(args.basis / (name + ".npy")) for name in ("e", "u")}
    hashes["adj_sha256"] = base.digest(view / "adj.npz")
    if any(diagnostics[k] != digest for k, digest in hashes.items()):
        raise ValueError("Adjacency or eigensystem differs from the basis diagnostics")
    # Fingerprint the implementation actually imported via PYTHONPATH, including
    # the inherited transformer, its encoder, initialization and device seeding.
    source = {}
    for obj in (type(net), type(net.eig_encoder), type(net.mha), type(net.ffn), base.logits,
                base.build_training_model, build_candidate, init_linear, base.optimizer_groups,
                base.seed_everything, base.resolve_device):
        if obj.__module__ not in source:
            source[obj.__module__] = base.digest(Path(inspect.getfile(obj)))
    splits = {}
    for name in ("train", "valid"):
        record = meta["splits"][name]
        for filename, key in ((name + ".npy", "ids_sha256"), ("y_" + name + ".npy", "labels_sha256")):
            splits[filename] = base.digest(args.data / filename)
            if splits[filename] != record[key]:
                raise ValueError(f"Official split fingerprint mismatch: {filename}")
    return dict(**hashes, x_sha256=base.digest(view / "x.npy"), metadata_sha256=base.digest(args.data / "metadata.json"),
                diagnostics_sha256=base.digest(args.basis / "diagnostics.json"), view=cfg["view"],
                nodes=diagnostics["nodes"], rank=diagnostics["rank"], split=meta["split"],
                train_count=meta["splits"]["train"]["count"], valid_count=meta["splits"]["valid"]["count"],
                train_source_sha256=base.digest(Path(__file__)), module_sha256=source, split_sha256=splits)


def load_locked(out):
    lock = read(out / "lock.json")
    for name, key in (("best.pt", "checkpoint_sha256"), ("inputs.json", "inputs_sha256"),
                      ("config.json", "config_sha256"), ("result.json", "result_sha256"),
                      ("valid_predictions.npy", "validation_predictions_sha256")):
        if base.digest(out / name) != lock[key]:
            raise ValueError(f"Validation-locked artifact has changed: {name}")
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    if (ckpt["config"] != read(out / "config.json")
            or (ckpt["epoch"], ckpt["valid"]["hits"], ckpt["valid"]["count"]) !=
               (lock["epoch"], lock["validation_hits"], lock["validation_count"])):
        raise ValueError("Checkpoint configuration, epoch or validation result differs from lock")
    return ckpt, lock


def run(args):
    out = args.out
    training = args.action == "train"
    if training:
        if out.exists():
            raise FileExistsError(out)
        cfg = training_config(args)
    else:
        ckpt, lock = load_locked(out)
        cfg = ckpt["config"]
    device = base.resolve_device(args.device)
    base.seed_everything(cfg["seed"], device)
    meta = read(args.data / "metadata.json")
    if (meta["dataset"], meta["split"], meta["num_classes"]) != ("ogbn-mag", "time", base.NCLASS):
        raise ValueError("Expected the official MAG time-split venue prediction task")
    view = args.data / cfg["view"]
    x = base.tensor(view / "x.npy", device)
    e, u = [base.tensor(args.basis / (name + ".npy"), device) for name in ("e", "u")]
    if x.ndim != 2:
        raise ValueError("Expected two-dimensional node features")
    net = build(cfg, x.shape[1], device)
    identity = inputs(args, cfg, meta, net)
    expected = meta["num_nodes_by_type"]["paper"] if cfg["view"] == "paper" else sum(meta["num_nodes_by_type"].values())
    if (e.ndim != 1 or u.shape != (len(x), len(e)) or len(x) != expected
            or (len(x), len(e)) != (identity["nodes"], identity["rank"])):
        raise ValueError("Inconsistent feature, node or eigensystem dimensions")
    if not training and identity != read(out / "inputs.json"):
        raise ValueError("Frozen graph, basis, features, splits or source have changed")
    if cfg["architecture"] == "original":
        forward = partial(original_logits, net, x, e, u, checkpoint_blocks=cfg["checkpoint_blocks"])
    else:
        propagate = base.normalized_propagation(view / "adj.npz", device, cfg["aggregation"], cfg["edge_chunk"])
        forward = partial(base.logits, net, x, e, u, propagate, checkpoint_blocks=cfg["checkpoint_blocks"])
    valid = base.load_split(args.data, "valid", meta, device)
    print(json.dumps(dict(action=args.action, nodes=len(x), rank=len(e), device=str(device), **cfg)), flush=True)
    if training:
        train = base.load_split(args.data, "train", meta, device)
        fit = train_original if cfg["architecture"] == "original" else base.run_training
        fit(args, cfg, net, forward, train, valid, identity, device)
        # Bind the generated validation predictions to the selected checkpoint
        # without exposing test labels while training or selecting this run.
        lock = read(out / "lock.json")
        if base.digest(out / "best.pt") != lock["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed before validation replay")
        ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state"], strict=True)
    net.eval()
    with TemporaryDirectory(dir=out, prefix="validation-replay-") as work:
        pred_path = Path(work) / "valid_predictions.npy"
        replay = base.evaluate(forward, *valid, save_predictions=pred_path)
        if (replay["hits"], replay["count"]) != (lock["validation_hits"], lock["validation_count"]):
            raise ValueError("Validation counts failed replay")
        if training:
            lock.update(validation_predictions_sha256=base.digest(pred_path),
                        config_sha256=base.digest(out / "config.json"), result_sha256=base.digest(out / "result.json"))
            pred_path.replace(out / "valid_predictions.npy")
            base.write_json(out / "lock.json", lock)
            return
        if base.digest(pred_path) != lock["validation_predictions_sha256"]:
            raise ValueError("Validation predictions failed node-by-node replay")
    test = base.load_split(args.data, "test", meta, device)
    result = base.evaluate(forward, *test, save_predictions=out / "test_predictions.npy")
    result.update(epoch=lock["epoch"], checkpoint_sha256=lock["checkpoint_sha256"], validation_replay=replay,
                  predictions_sha256=base.digest(out / "test_predictions.npy"), split="test",
                  test_inputs=meta["splits"]["test"], lock_sha256=base.digest(out / "lock.json"), **base.resources(device))
    base.write_json(out / "test.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
