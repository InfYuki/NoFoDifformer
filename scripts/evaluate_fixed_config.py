"""Train one fixed NoFoDifformer configuration on multiple dataset splits."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from scripts.tune_nofo import (DATASETS, ROOT, SPACE, accuracy, make_model,
                               seed_all, train_trial, write_json)
from utils import get_split


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path):
    return (ROOT / path).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cuda", type=int, default=0, help="GPU index; -1 for CPU")
    parser.add_argument("--split-seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--split-dir", type=Path,
                        help="Optional directory containing split_XX/split.npz files")
    parser.add_argument("--training-seed-offset", type=int, default=1000000)
    parser.add_argument("--epoch", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.epoch < 1 or args.patience < 1 or not args.split_seeds:
        parser.error("epoch, patience and the number of split seeds must be positive")
    if args.training_seed_offset < 0:
        parser.error("training-seed-offset must be nonnegative")
    if len(set(args.split_seeds)) != len(args.split_seeds):
        parser.error("split seeds must be unique")
    return args


def read_config(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    config = raw.get("config", raw)
    missing = set(SPACE) - set(config)
    if missing:
        raise ValueError(f"Missing hyperparameters: {sorted(missing)}")
    extra = set(config) - set(SPACE)
    if extra:
        raise ValueError(f"Unknown hyperparameters: {sorted(extra)}")
    for name in ("nlayer", "k", "num_layers", "num_freq", "hidden_dim", "dim", "nheads"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["dim"] % 2:
        raise ValueError("dim must be even for the spectral encoder")
    for name in ("Omega", "delta_min", "lr", "weight_decay",
                 "feat_dropout", "tran_dropout", "prop_dropout"):
        if (isinstance(config[name], bool) or
                not isinstance(config[name], (int, float)) or
                not math.isfinite(config[name])):
            raise ValueError(f"{name} must be a finite number")
    if config["Omega"] <= 0 or config["delta_min"] < 0 or config["lr"] <= 0:
        raise ValueError("Omega and lr must be positive; delta_min must be nonnegative")
    if config["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative")
    for name in ("feat_dropout", "tran_dropout", "prop_dropout"):
        if not 0 <= config[name] < 1:
            raise ValueError(f"{name} must be in [0, 1)")
    return config


def get_indices(args, y, nclass, split_seed, device):
    if args.split_dir is None:
        seed_all(split_seed)
        indices = tuple(torch.as_tensor(index, dtype=torch.long).cpu()
                        for index in get_split(args.dataset, y, nclass, split_seed))
    else:
        path = resolve(args.split_dir) / f"split_{split_seed:02d}" / "split.npz"
        with np.load(path) as saved:
            indices = tuple(torch.as_tensor(saved[name], dtype=torch.long)
                            for name in ("train", "valid", "test"))
    joined = torch.cat(indices)
    if (len(joined) != len(y) or torch.unique(joined).numel() != len(y) or
            joined.min() < 0 or joined.max() >= len(y)):
        raise ValueError(f"Invalid split for seed {split_seed}")
    return indices, tuple(index.to(device) for index in indices)


def main():
    args = parse_args()
    config_path = resolve(args.config)
    config = read_config(config_path)
    data_path = ROOT / "data" / f"{args.dataset}.pt"
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    device = torch.device("cpu" if args.cuda < 0 else f"cuda:{args.cuda}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --cuda -1 for CPU")
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = Path("runs/nofo_fixed") / args.dataset / f"{config_path.stem}_{stamp}"
    output_dir = resolve(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")

    e, u, x, y = torch.load(data_path, map_location="cpu")
    y = y.argmax(dim=1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)
    nclass = int(y.max().item()) + 1
    data = (e.to(device), u.to(device), x.to(device), y.to(device), nclass)
    output_dir.mkdir(parents=True)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "manifest.json", {
        "dataset": args.dataset,
        "model": "models.model_DTGFKAN.GrokFormer_KAN",
        "config_path": str(config_path),
        "device": str(device),
        "split_seeds": args.split_seeds,
        "split_source": str(resolve(args.split_dir)) if args.split_dir else "utils.get_split",
        "training_seed_offset": args.training_seed_offset,
        "epoch": args.epoch,
        "patience": args.patience,
        "checkpoint_rule": "minimum validation cross-entropy",
        "test_rule": "once per run after restoring the best validation checkpoint",
        "sha256": {str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
                   for path in (data_path, ROOT / "models/model_DTGFKAN.py",
                                ROOT / "scripts/tune_nofo.py", ROOT / "utils.py")},
        "config_sha256": sha256(config_path),
    })

    results = []
    for split_seed in args.split_seeds:
        run_dir = output_dir / f"run_{split_seed:02d}"
        run_dir.mkdir()
        indices_cpu, split = get_indices(args, y, nclass, split_seed, device)
        np.savez_compressed(run_dir / "split.npz", train=indices_cpu[0].numpy(),
                            valid=indices_cpu[1].numpy(), test=indices_cpu[2].numpy())
        training_seed = args.training_seed_offset + split_seed
        metrics, state = train_trial(config, data, split, device,
                                     args.epoch, args.patience, training_seed)
        seed_all(training_seed)
        model = make_model(config, nclass, x.shape[1], device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            test_idx = split[2]
            test_accuracy = accuracy(model(*data[:3])[test_idx], data[3][test_idx])
        torch.save(state, run_dir / "best.pt")
        result = {"split_seed": split_seed, "training_seed": training_seed,
                  "test_accuracy": test_accuracy, **metrics}
        write_json(run_dir / "result.json", result)
        results.append(result)
        print(f"run={split_seed} val={metrics['val_accuracy']:.4f} "
              f"test={test_accuracy:.4f} best_epoch={metrics['best_epoch']}", flush=True)

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    scores = np.asarray([row["test_accuracy"] for row in results])
    summary = {"dataset": args.dataset, "config": config,
               "runs": len(results), "mean_test_accuracy": float(scores.mean()),
               "sample_sd_test_accuracy": float(scores.std(ddof=1)) if len(scores) > 1 else None,
               "results": results}
    write_json(output_dir / "summary.json", summary)
    if len(scores) > 1:
        print(f"RESULT {args.dataset}: {100*scores.mean():.2f}% +/- "
              f"{100*scores.std(ddof=1):.2f}%", flush=True)
    else:
        print(f"RESULT {args.dataset}: {100*scores.mean():.2f}%", flush=True)


if __name__ == "__main__":
    main()
