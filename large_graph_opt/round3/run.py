"""Train and replay a paired third-round unit."""

import argparse
from contextlib import nullcontext
import hashlib
import io
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from large_graph_opt.round2.splits import development_indices, split_metadata


PRESETS = ("default", "readout_half", "head_half", "kv20", "ffn256")


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def score(logits, labels, degrees, roman):
    from torch.nn.functional import cross_entropy

    matches = (logits.argmax(1) == labels).detach().cpu().numpy()
    categories = labels.detach().cpu().numpy()
    cuts = [2, 3] if roman else [2, 5, 12]
    buckets = np.searchsorted(cuts, degrees, side="left")

    def groups(values, keys):
        result = {}
        for key in keys:
            mask = values == key
            total = int(mask.sum())
            correct = int(matches[mask].sum())
            result[str(key)] = dict(total=total, correct=correct,
                                    accuracy=correct / total if total else None)
        return result

    per_class = groups(categories, range(logits.shape[1]))
    per_degree = groups(buckets, range(len(cuts) + 1))
    recall = [row["accuracy"] for row in per_class.values() if row["total"]]
    return dict(correct=int(matches.sum()), total=len(matches), accuracy=float(matches.mean()),
                ce=cross_entropy(logits, labels).item(), per_class=per_class,
                macro_recall=float(np.mean(recall)), degree_cutoffs=cuts,
                degree_buckets=per_degree, degree_by_class={
                    str(bucket): groups(np.where(buckets == bucket, categories, -1),
                                        range(logits.shape[1]))
                    for bucket in range(len(cuts) + 1)
                })


def run(args, *, prepare_inputs=None, augment_model=None, strategy=None, data_loader=None):
    import torch
    from ablations.models import init_linear
    from large_graph_opt.features import degree_features, undirected_adjacency
    from large_graph_opt.round3.operators import SCALED, adjacency_tensors, install, scale_points, shared_response
    from models.model_DTGFKAN import FeedForwardNetwork
    from nofo_device import resolve_device
    from scripts.official_data import load_official_data, official_split_id
    from scripts.train import build_training_model
    from utils import seed_everything

    roman = args.dataset == "roman-empire"
    split = args.unit if args.official and roman else 0
    identity = {key: getattr(args, key) for key in ("dataset", "unit", "seed", "arm", "preset")}
    if strategy is not None:
        identity["recipe"] = strategy.name
    path = args.out / "checkpoint.pt"
    report = args.out / ("official_validation.json" if args.official else "development.json")
    test_path = args.out / "official_test.json"
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.replay:
        prior = json.loads(report.read_text())
        checkpoint_hash = digest(path)
        if any(prior[key] != value for key, value in identity.items()) or prior["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Validation record and checkpoint do not match the requested run")
        locked = dict(identity, checkpoint_sha256=checkpoint_hash)
        if args.test:
            entries = json.loads(args.lock.read_text())["checkpoints"]
            if not any(all(row.get(key) == value for key, value in locked.items()) for row in entries):
                raise ValueError("Checkpoint is absent from the test lock")
            if test_path.exists():
                raise FileExistsError(test_path)
    elif not args.snapshot_existing and (path.exists() or report.exists()):
        raise FileExistsError(f"Run already exists in {args.out}")

    dev = torch.device(resolve_device(args.device))
    seed_everything(args.seed, dev)
    backend = getattr(torch, dev.type, None)
    if dev.type != "cpu":
        backend.reset_peak_memory_stats(dev)

    split_id = official_split_id(args.dataset, split, 0)
    (e, u, x, y), ids = (data_loader or load_official_data)(args.dataset, args.root / "nofo_cache", split_id)
    input_metadata = {}
    if prepare_inputs is not None:
        e, u, x, input_metadata = prepare_inputs(args, e, u, x)
    if not args.official:
        ids = development_indices(args.dataset, args.root, ids[0], y, args.unit)
    partition_hashes = split_metadata(ids[:2] if args.official else ids)
    source = args.edges or args.root / "roman_empire.npz"
    if args.dataset == "ogbn-arxiv" and args.edges is None:
        source = io.BytesIO()
        raw = np.loadtxt(args.root / "arxiv/raw/edge.csv.gz", delimiter=",", dtype=np.int32)
        np.savez(source, edges=raw)
        source.seek(0)
        del raw

    with np.load(source) as archive:
        graph = undirected_adjacency(archive["edges"], len(x))
    degrees = np.diff(graph.indptr)
    neighbor_variance = None
    if args.arm.startswith(("gated", "graph_gate")):
        denom = np.maximum(degrees, 1)
        degree_float = degrees.astype(np.float64)
        neighbor_variance = np.maximum(
            (graph @ degree_float ** 2) / denom - ((graph @ degree_float) / denom) ** 2, 0
        )
    x = torch.cat((x, torch.from_numpy(degree_features(graph))), dim=1)
    train_x = x[torch.as_tensor(ids[0])]
    x = (x - train_x.mean(0)) / train_x.std(0).clamp_min(1e-6)
    del train_x, graph
    cfg = SimpleNamespace(
        architecture="band_residual", optimization="original", nlayer=getattr(args, "graph_depth", 3),
        hidden_dim=getattr(args, "hidden_dim", 128), dim=16, nheads=2, k=getattr(args, "k", 3), num_layers=1,
        num_freq=getattr(args, "num_freq", 8),
        Omega=50., delta_min=.25, weight_penalty=1e-4, tran_dropout=.4,
        feat_dropout=.45 if roman else .30, prop_dropout=0., norm="layer",
    )
    net = build_training_model(cfg, 18 if roman else 40, x.shape[1], dev)
    seed_everything(args.seed + 1_000_003, dev)
    readout_dropout = getattr(args, "readout_dropout", None)
    kv_dropout = getattr(args, "kv_dropout", None)
    ffn_width = getattr(args, "ffn_width", None)
    net.feat_dp2.p = (readout_dropout if readout_dropout is not None else
                      net.feat_dp2.p * (.5 if args.preset in {"readout_half", "head_half"} else 1.))
    if kv_dropout is not None or args.preset == "kv20":
        net.mha.att_dropout.p = kv_dropout if kv_dropout is not None else .20
    if ffn_width is None:
        ffn_width = 256 if args.preset == "ffn256" else net.ffn.layer1.out_features
    if ffn_width != net.ffn.layer1.out_features:
        old = net.ffn
        keep = min(ffn_width, old.layer1.out_features)
        net.ffn = FeedForwardNetwork(old.layer1.in_features, ffn_width, old.layer2.out_features).to(dev)
        net.ffn.apply(init_linear)
        with torch.no_grad():
            net.ffn.layer1.weight[:keep].copy_(old.layer1.weight[:keep])
            net.ffn.layer1.bias[:keep].copy_(old.layer1.bias[:keep])
            net.ffn.layer2.weight[:, :keep].copy_(old.layer2.weight[:, :keep])
            net.ffn.layer2.bias.copy_(old.layer2.bias)
    if getattr(args, "ffn_activation", "gelu") == "silu":
        net.ffn.gelu = torch.nn.SiLU()
    if hasattr(source, "seek"):
        source.seek(0)
    install(net, source, len(x), dev, args.arm)
    if augment_model is not None:
        augment_model(net, args)
    seed_everything(args.seed, dev)
    e, u, x, y = (v.to(dev) for v in (e, u, x, y))
    slope = {name: p for name, p in net.eig_encoder.named_parameters()
             if name.split(".")[0] in {"freq_deltas_layers", "freq_bias_layers"} and p.requires_grad}
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    model_config = dict(vars(cfg), preset=args.preset)
    if isinstance(net.ffn.gelu, torch.nn.SiLU):
        model_config["ffn_activation"] = "silu"
    decay = getattr(args, "decay", .0005)
    lr = getattr(args, "lr", .005)
    freq_no_decay = getattr(args, "freq_no_decay", False) or args.arm in {"s3_no_decay", "s3_nodecay"}
    if prepare_inputs is not None:
        model_config.update(ffn_width=ffn_width, readout_dropout=net.feat_dp2.p,
                            kv_dropout=net.mha.att_dropout.p, augment=args.augment,
                            freq_no_decay=freq_no_decay, lr=lr, decay=decay)
    metadata = dict(identity, split=split, partitions=partition_hashes,
                    partition_seed=42 + args.unit if roman and not args.official else None,
                    model=model_config, parameters=params,
                    edges_sha256=digest(source) if isinstance(source, Path) else hashlib.sha256(source.getbuffer()).hexdigest(),
                    spectral_sha256=hashlib.sha256(e.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                    precision=str(x.dtype), **input_metadata)
    if strategy is not None:
        metadata["training_strategy"] = strategy.description

    def gate_summary(index, labels):
        parameters = net.gate_bias.expand(len(x))
        if hasattr(net, "gate_weight"):
            features = x[:, -22:]
            if hasattr(net, "gate_permutation"):
                features = features.index_select(0, net.gate_permutation)
            parameters = parameters + (features @ net.gate_weight).reshape(-1)
        beta = parameters[index].detach().cpu().numpy()
        nodes = index.detach().cpu().numpy()
        cutoffs = [2, 3] if roman else [2, 5, 12]
        variance_cuts = np.unique(np.quantile(neighbor_variance[np.asarray(ids[0])], [.25, .5, .75]))

        def describe(groups):
            return {
                str(key): dict(count=int((groups == key).sum()),
                               mean=float(beta[groups == key].mean()),
                               std=float(beta[groups == key].std()))
                for key in np.unique(groups)
            }

        return dict(label=describe(labels.detach().cpu().numpy()),
                    degree=describe(np.searchsorted(cutoffs, degrees[nodes], side="left")),
                    neighbor_variance=describe(np.searchsorted(
                        variance_cuts, neighbor_variance[nodes], side="left")),
                    neighbor_variance_cutoffs=variance_cuts.tolist())

    def evaluate(which, *, detailed=False):
        net.eval()
        index = torch.as_tensor(ids[which], device=dev)
        with torch.no_grad():
            logits, labels = net(e, u, x)[index], y[index]
            if detailed:
                metrics = score(logits, labels, degrees[np.asarray(ids[which])], roman)
                if neighbor_variance is not None:
                    metrics["gate"] = gate_summary(index, labels)
                return metrics
            return (int((logits.argmax(1) == labels).sum().item()),
                    torch.nn.functional.cross_entropy(logits, labels).item())

    def restore():
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["metadata"] != metadata:
            raise ValueError("Checkpoint metadata does not match the loaded run")
        net.load_state_dict(ckpt["weights"])
        return ckpt["epoch"]

    if args.replay:
        restore()
        valid = evaluate(1, detailed=True)
        if valid["correct"] != prior["score"]["correct"] or valid["total"] != prior["score"]["total"]:
            raise ValueError(f"Frozen validation replay does not match: {valid['correct']} vs {prior['score']['correct']}")
        if args.test:
            save_json(test_path, dict(locked, valid=valid, test=evaluate(2, detailed=True)))
        print(json.dumps(valid), flush=True)
        return

    group = [{"params": list(net.parameters()), "weight_decay": decay}]
    if freq_no_decay:
        freq = {id(p) for p in slope.values()}
        group = [{"params": [p for p in net.parameters() if id(p) not in freq], "weight_decay": decay},
                 {"params": list(slope.values()), "weight_decay": 0.}]
    opt = strategy.optimizer(group, lr) if strategy else torch.optim.Adam(group, lr=lr)
    loss_function = strategy.loss if strategy else torch.nn.functional.cross_entropy
    epochs = args.epochs or ((2000 if roman else 1000) if args.official else (1200 if roman else 700))
    patience = (300 if args.official else 200) if roman else 100
    tr = torch.as_tensor(ids[0], device=dev)
    trace = []
    diagnostic = {}
    grad_active = {}

    def spectral_snapshot():
        net.eval()
        encoder = net.eig_encoder
        points = scale_points(e) if args.arm in SCALED else e
        layers = []
        transform = net.transformer_encoder
        instance_transform = vars(net).get("transformer_encoder")
        adjacency = None
        if hasattr(net, "gate_bias"):
            if hasattr(source, "seek"):
                source.seek(0)
            adjacency = adjacency_tensors(source, len(x), dev)

        def inspect_layer(hidden, spectral, layer):
            response = shared_response(net, e, args.arm)
            shared = u @ (response * (u.T @ hidden))
            values = dict(layer=layer, hidden_l2=hidden.norm().item(),
                          spectral_l2=spectral.norm().item(), shared_projection_l2=shared.norm().item())
            if adjacency is not None:
                row, col, weight, _ = adjacency
                neighbors = torch.zeros_like(hidden).index_add(
                    0, row, hidden.index_select(0, col) * weight
                )
                gate = net.gate_bias
                if hasattr(net, "gate_weight"):
                    features = x[:, -22:]
                    if hasattr(net, "gate_permutation"):
                        features = features.index_select(0, net.gate_permutation)
                    gate = gate + features @ net.gate_weight
                values["gated_residual_l2"] = (gate * (neighbors - hidden)).norm().item()
            def record_gate(_, __, logits):
                weight = logits.softmax(-1)[:, 2:3]
                values["gated_spectral_l2"] = (weight * spectral).norm().item()
                values["gated_shared_projection_l2"] = (weight * shared).norm().item()

            handle = net.gate_linear.register_forward_hook(record_gate)
            try:
                output = transform(hidden, spectral, layer)
            finally:
                handle.remove()
            layers.append(values)
            return output

        with torch.no_grad():
            net.transformer_encoder = inspect_layer
            try:
                net(e, u, x)
            finally:
                if instance_transform is None:
                    del net.transformer_encoder
                else:
                    net.transformer_encoder = instance_transform
            frequencies = [encoder._construct_freqs(i) for i in range(encoder.num_layers)]
            phases = [
                [points.reshape(-1, 1).pow(order).mul(freq.reshape(1, -1)).cpu().tolist()
                 for order in range(1, encoder.k + 1)]
                for freq in frequencies
            ]
            response = shared_response(net, e, args.arm).expand(len(e), -1)
            if response.shape[1] == 1:
                response = response.squeeze(1)
            elif hasattr(net.alpha, "channels_per_group"):
                response = response[:, ::net.alpha.channels_per_group]
            phase_matrix = np.asarray(phases, dtype=np.float64).transpose(2, 0, 1, 3).reshape(len(e), -1)
            basis = np.column_stack((np.ones(len(e)), np.sin(phase_matrix), np.cos(phase_matrix)))
            singular = np.linalg.svd(basis, compute_uv=False)
            return dict(basis_singular_values=singular.tolist(), points=points.reshape(-1).cpu().tolist(),
                        frequencies=[freq.cpu().tolist() for freq in frequencies],
                        phase=phases, response=response.cpu().tolist(),
                        layers=layers)

    if args.snapshot_existing:
        recorded = json.loads(report.read_text())
        if digest(path) != recorded["checkpoint_sha256"]:
            raise ValueError("Spectral snapshot checkpoint hash mismatch")
        diagnostic["initial"] = spectral_snapshot()
        diagnostic["best_epoch"] = restore()
        diagnostic["best"] = spectral_snapshot()
        save_json(args.out / "gated_spectral_snapshot.json", diagnostic)
        return
    if args.spectral_trace:
        diagnostic["initial"] = spectral_snapshot()
    best, best_ce, stale = -1, math.inf, 0
    training_started = time.monotonic()
    for epoch in range(1, epochs + 1):
        net.train()
        if strategy is not None:
            strategy.start_epoch(opt, epoch, epochs, lr)
        opt.zero_grad()
        step_started = time.monotonic()
        loss = loss_function(net(e, u, x)[tr], y[tr])
        loss.backward()
        if epoch == 1 and dev.type != "cpu":
            backend.synchronize(dev)
        if epoch == 1:
            forward_backward_seconds = time.monotonic() - step_started
        gradients = {name: dict(ce_grad_l2=p.grad.detach().norm().item(),
                                decay_l2=(p.detach().norm() * g["weight_decay"]).item())
                     for g in opt.param_groups for name, p in slope.items()
                     if p.grad is not None and any(v is p for v in g["params"])}
        if args.spectral_trace:
            before_step = {name: p.detach().clone() for name, p in slope.items()}
            for name, parameter in net.named_parameters():
                if parameter.grad is not None and name not in grad_active:
                    grad_active[name] = parameter.numel()
        opt.step()
        if args.spectral_trace:
            for name, values in gradients.items():
                values["update_l2"] = (slope[name].detach() - before_step[name]).norm().item()
        with strategy.selection_weights(net, epoch) if strategy else nullcontext():
            correct, ce = evaluate(1)
            if not math.isfinite(ce):
                raise ArithmeticError("nonfinite selection loss")
            row = dict(epoch=epoch, train_ce=loss.item(), selection_correct=correct,
                       selection_ce=ce, frequency=gradients)
            if strategy is not None:
                row["lr"] = opt.param_groups[0]["lr"]
            trace.append(row)
            if correct > best:
                best = correct
                torch.save(dict(metadata=metadata, weights=net.state_dict(), epoch=epoch),
                           path.with_suffix(".partial"))
                path.with_suffix(".partial").replace(path)
        if ce < best_ce:
            best_ce, stale = ce, 0
        else:
            stale += 1
        if stale >= patience:
            break

    seconds = time.monotonic() - training_started
    best_epoch = restore()
    if args.spectral_trace:
        diagnostic["best"] = spectral_snapshot()
        diagnostic["grad_active_tensors"] = grad_active
        diagnostic["grad_active_parameters"] = sum(grad_active.values())
    selected = evaluate(1, detailed=True)
    scored = selected if args.official else evaluate(2, detailed=True)
    resources = dict(seconds=seconds, total_seconds=time.monotonic() - started,
                     forward_backward_seconds=forward_backward_seconds,
                     peak_allocated_bytes=backend.max_memory_allocated(dev) if dev.type != "cpu" else None,
                     peak_reserved_bytes=backend.max_memory_reserved(dev) if dev.type != "cpu" else None,
                     propagation_steps_per_forward=net.nlayer * (2 if args.arm in {"quadratic", "nonreturn", "quadratic_offdiag"} else 1))
    training = dict(metadata, valid=selected["accuracy"], best_epoch=best_epoch,
                    epochs=epoch, budget=epochs, patience=patience, lr=lr, decay=decay,
                    seconds=seconds, resources=resources, trace=trace)
    if args.spectral_trace:
        training["spectral_trace"] = diagnostic
    save_json(args.out / "training.json", training)
    save_json(report, dict(metadata, training={k: v for k, v in training.items() if k not in {"trace", "spectral_trace"}},
                           selection=selected, score=scored, checkpoint_sha256=digest(path)))
    print(json.dumps(dict(identity, score=scored["accuracy"], resources=resources)), flush=True)


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, choices=("roman-empire", "ogbn-arxiv"))
    parser.add_argument("--unit", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--preset", default="default", choices=PRESETS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--spectral-trace", action="store_true", help="Record initial and best spectral diagnostics")
    parser.add_argument("--snapshot-existing", action="store_true", help="Measure an existing checkpoint and its initial model")
    return parser


def validate_protocol(parser, args):
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.replay and not args.official:
        parser.error("--replay requires --official")
    if args.snapshot_existing and (args.replay or args.test):
        parser.error("--snapshot-existing cannot be used with --replay or --test")
    if args.test and not (args.replay and args.lock):
        parser.error("--test requires --replay and --lock")
    if args.official:
        limit = 10 if args.dataset == "roman-empire" else 3
        if not 0 <= args.unit < limit or args.seed != 42 + args.unit:
            parser.error("Official runs require the registered unit and seed pairing")


def main():
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    validate_protocol(parser, args)
    run(args)


if __name__ == "__main__":
    main()
