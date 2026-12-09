"""Equal-budget, validation-only joint Optuna search and locked paired confirmation."""
import argparse
import hashlib
import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import optuna
import torch

from nofo_device import resolve_device
from ablations.protocol import DATASETS, ROOT, get_split, sha256
from scripts.train_nofo_candidates import historical, read, train, write

FAMILIES = ("original", "modified", "grok")
CHANGES = ("freq_no_decay", "unit_alpha", "second_off")
DEV = list(range(201, 204))
CONFIRM = list(range(301, 311))
TRIALS = 24
COMMON = {
    "k": [1, 2, 3, 4, 5], "nlayer": [1, 2, 3],
    "nheads": [1, 2], "hidden_dim": [64, 128],
    "tran_dropout": [0.0, 0.3, 0.5, 0.7], "prop_dropout": [0.0, 0.3, 0.5, 0.7],
    "feat_dropout": [0.0, 0.3, 0.5, 0.7], "lr": [0.001, 0.003, 0.005, 0.01, 0.02],
    "weight_decay": [0.0, 0.00005, 0.0005, 0.001],
}
SPECTRAL = {
    "num_freq": [4, 8, 16, 32], "num_layers": [1, 2],
    "Omega": [16.0, 40.0, 50.0, 100.0], "delta_min": [0.05, 0.25, 0.5],
}


def immutable(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError("Recorded protocol or result differs: %s" % path)
    else:
        write(path, obj)


@contextmanager
def writer_lock(folder):
    # Advisory OS locks survive a killed worker without leaving a stale owner.
    import os
    with (folder / "writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def protocol(args, archive):
    history = historical(archive, args.dataset)
    method = "grok" if args.family == "grok" else "nofo"
    winner = history[method]
    anchor = winner["config"]
    # The original/modified NoFo width is controlled by num_freq, not dim.
    choices = dict(COMMON, **({"dim": [8, 16, 32, 64]} if method == "grok" else SPECTRAL))
    # Common anchor values are included in both methods' shared search dimensions.
    space = {}
    for name, values in choices.items():
        anchors = [h["config"][name] for h in history.values() if name in h["config"]]
        space[name] = sorted(set(values + anchors))
    arm = CHANGES[0] if args.family == "modified" else args.family
    if args.family == "modified":
        space["arm"] = list(CHANGES)
    paths = ["scripts/tune_nofo_joint.py", "scripts/train_nofo_candidates.py",
             "models/nofo_experimental.py", "models/model_DTGFKAN.py", "ablations/models.py",
             "ablations/protocol.py", "nofo_device.py"]
    return dict(dataset=args.dataset, family=args.family, search_space=space, anchor_config=anchor,
                anchor_arm=arm, historical_candidate=winner["candidate"], optimizer="Adam",
                sampler="Optuna TPESampler", search_seed=41207, trials=TRIALS,
                dev_seeds=DEV, confirm_seeds=CONFIRM, selection=["max mean val_accuracy",
                    "min mean val_loss", "min trial"], torch_version=str(torch.__version__),
                optuna_version=optuna.__version__, numpy_version=np.__version__,
                source_sha256={name: sha256(ROOT / name) for name in paths},
                upstream_sha256=sha256(archive / "upstream/model.py"),
                data_sha256=sha256(ROOT / "data" / (args.dataset + ".pt")))


def load_inputs(dataset, device, archive, seeds):
    device = resolve_device(device)
    spec = importlib.util.spec_from_file_location("official_grok", str(archive / "upstream/model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    e, u, x, y = torch.load(ROOT / "data" / (dataset + ".pt"), map_location="cpu")
    y = y.argmax(1) if y.ndim > 1 and y.size(1) > 1 else y.reshape(-1)
    inputs = [t.to(device) for t in (e, u, x)]
    splits = {}
    for seed in seeds:
        split = get_split(y, int(y.max()) + 1, seed)
        hashes = [hashlib.sha256(i.numpy().tobytes()).hexdigest() for i in split]
        splits[seed] = (tuple(i.to(device) for i in split), hashes)
    return (inputs, y.to(device), splits, mod.GrokFormer)


def fit_seed(folder, stage, arm, seed, cfg, inputs):
    graph, labels, splits, grok = inputs
    ix, hashes = splits[seed]
    train(folder, stage, arm, 1.0, seed, cfg, graph, labels, ix, hashes, grok)
    record = read(folder / "result.json")
    if ("test_accuracy" in record) != (stage == "confirm"):
        raise ValueError("Test metric does not match stage at %s" % folder)
    return record


def develop(folder, meta, inputs):
    sampler = optuna.samplers.TPESampler(seed=meta["search_seed"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    anchor = {k: meta["anchor_config"][k] for k in meta["search_space"] if k != "arm"}
    if meta["family"] == "modified":
        anchor["arm"] = meta["anchor_arm"]
    study.enqueue_trial(anchor)
    if meta["family"] == "modified":
        for arm in CHANGES[1:]:
            study.enqueue_trial({"arm": arm})
    # Replay completed objectives in order so TPE sees the identical history/RNG
    # after restart. Per-seed atomic records also resume an interrupted trial.
    def objective(trial):
        sampled = {k: trial.suggest_categorical(k, v) for k, v in meta["search_space"].items()}
        arm = sampled.pop("arm", meta["family"])
        cfg = dict(meta["anchor_config"], **sampled)
        path = folder / "trials" / ("%03d" % trial.number)
        rows = [fit_seed(path / str(seed), "dev", arm, seed, cfg, inputs) for seed in DEV]
        summary = dict(trial=trial.number, arm=arm, config=cfg, dev_seeds=DEV,
                       val_accuracy=float(np.mean([r["val_accuracy"] for r in rows])),
                       val_loss=float(np.mean([r["val_loss"] for r in rows])))
        immutable(path / "summary.json", summary)
        return summary["val_accuracy"]
    study.optimize(objective, n_trials=meta["trials"])


def freeze(folder, meta):
    rows = [read(folder / "trials" / ("%03d" % i) / "summary.json") for i in range(meta["trials"])]
    for i, row in enumerate(rows):
        if row["trial"] != i or row["dev_seeds"] != DEV or "test_accuracy" in row:
            raise ValueError("Invalid development record %s trial %s" % (folder, i))
    best = max(rows, key=lambda r: (r["val_accuracy"], -r["val_loss"], -r["trial"]))
    immutable(folder / "frozen.json", dict(best, confirm_seeds=CONFIRM,
                                           protocol_sha256=sha256(folder / "protocol.json")))


def verify_global_freeze(root):
    hashes = {}
    for ds in DATASETS:
        for family in FAMILIES:
            folder = root / ds / family
            locked = read(folder / "frozen.json")
            if locked["protocol_sha256"] != sha256(folder / "protocol.json"):
                raise ValueError("Locked protocol mismatch: %s" % folder)
            hashes[ds + "/" + family] = sha256(folder / "frozen.json")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--stage", choices=("dev", "freeze", "confirm"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/nofo_joint")
    parser.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    folder = args.output / args.dataset / args.family
    folder.mkdir(parents=True, exist_ok=True)
    with writer_lock(folder):
        if args.stage == "freeze":
            freeze(folder, read(folder / "protocol.json"))
            return
        meta = protocol(args, args.archive)
        meta["device"] = str(resolve_device(args.device))
        immutable(folder / "protocol.json", meta)
        if args.stage == "dev":
            inputs = load_inputs(args.dataset, args.device, args.archive, DEV)
            develop(folder, meta, inputs)
            freeze(folder, meta)
        else:
            immutable(folder / "global_freeze.json", verify_global_freeze(args.output))
            locked = read(folder / "frozen.json")
            inputs = load_inputs(args.dataset, args.device, args.archive, CONFIRM)
            for seed in CONFIRM:
                fit_seed(folder / "confirm" / str(seed), "confirm", locked["arm"], seed,
                         locked["config"], inputs)


if __name__ == "__main__":
    main()
