"""Validation-only Optuna search for the model used by scripts.train.

Each split gets an independent search. The test set is evaluated exactly once,
after selecting a trial by validation accuracy (then validation loss).
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import random
import time

import numpy as np
import optuna
import torch
import torch.nn.functional as F

from models.model_DTGFKAN import GrokFormer_KAN
from utils import get_split, init_params


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
SPACE = {
    "nlayer": [1, 2, 3], "k": [1, 2, 3, 5],
    "num_layers": [1, 2, 3], "num_freq": [4, 8, 16, 32],
    "Omega": [50.0, 100.0], "delta_min": [0.05, 0.25, 0.5],
    "hidden_dim": [64, 128], "dim": [16, 32], "nheads": [1, 2],
    "lr": [0.005, 0.01], "weight_decay": [5e-5, 5e-4],
    "feat_dropout": [0.0, 0.3, 0.5, 0.7],
    "tran_dropout": [0.0, 0.3, 0.5, 0.7],
    "prop_dropout": [0.0, 0.3, 0.5, 0.7],
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="cora")
    parser.add_argument("--cuda", type=int, default=0, help="GPU index; use -1 for CPU")
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--split-seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--search-seed", type=int, default=2026)
    parser.add_argument("--epoch", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/nofo_optuna"))
    args = parser.parse_args()
    if args.trials < 1 or args.epoch < 1 or args.patience < 1:
        parser.error("trials, epoch and patience must be positive")
    if len(set(args.split_seeds)) != len(args.split_seeds):
        parser.error("split seeds must be unique")
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def accuracy(logits, labels):
    return (logits.argmax(dim=-1) == labels).float().mean().item()


def search_space(trial):
    return {name: trial.suggest_categorical(name, choices)
            for name, choices in SPACE.items()}


def make_model(config, nclass, nfeat, device):
    model = GrokFormer_KAN(
        nclass=nclass, nfeat=nfeat, nlayer=config["nlayer"],
        hidden_dim=config["hidden_dim"], dim=config["dim"],
        nheads=config["nheads"], k=config["k"],
        num_layers=config["num_layers"], num_freq=config["num_freq"],
        Omega=config["Omega"], delta_min=config["delta_min"],
        residual=True, tran_dropout=config["tran_dropout"],
        feat_dropout=config["feat_dropout"],
        prop_dropout=config["prop_dropout"], norm="none",
    ).to(device)
    model.apply(init_params)
    return model


def train_trial(config, data, split, device, epoch_limit, patience, seed):
    seed_all(seed)
    e, u, x, y, nclass = data
    train_idx, valid_idx, _ = split
    model = make_model(config, nclass, x.shape[1], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    start = time.perf_counter()
    for epoch in range(1, epoch_limit + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(e, u, x)
        loss = F.cross_entropy(logits[train_idx], y[train_idx])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(e, u, x)
            val_loss = F.cross_entropy(logits[valid_idx], y[valid_idx]).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(e, u, x)
        val_acc = accuracy(logits[valid_idx], y[valid_idx])
    return {
        "val_accuracy": val_acc,
        "val_loss": best_loss,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "train_seconds": time.perf_counter() - start,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }, best_state


def main():
    args = arguments()
    device = torch.device("cpu" if args.cuda < 0 else f"cuda:{args.cuda}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --cuda -1 for CPU")
    data_path = ROOT / "data" / f"{args.dataset}.pt"
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    output = (ROOT / args.output_dir).resolve() / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    seed_all(args.search_seed)
    e, u, x, y = torch.load(data_path, map_location="cpu")
    y = y.argmax(dim=1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)
    nclass = int(y.max().item()) + 1
    data = (e.to(device), u.to(device), x.to(device), y.to(device), nclass)

    manifest = {
        "model": "models.model_DTGFKAN.GrokFormer_KAN",
        "attention": "models.model_DTGFKAN.Diff_MultiHeadAttention_Optimized",
        "dataset": args.dataset, "device": str(device), "trials_per_split": args.trials,
        "split_seeds": args.split_seeds, "search_seed": args.search_seed,
        "epoch": args.epoch, "patience": args.patience,
        "selection": "maximum validation accuracy; tie: minimum validation loss; then trial number",
        "python": platform.python_version(), "torch": torch.__version__,
        "optuna": optuna.__version__, "cuda": torch.version.cuda,
        "sha256": {str(path.relative_to(ROOT)): digest(path) for path in
                   [data_path, ROOT / "scripts" / "tune_nofo.py",
                    ROOT / "models" / "model_DTGFKAN.py", ROOT / "utils.py"]},
    }
    write_json(output / "manifest.json", manifest)
    results = []

    for split_seed in args.split_seeds:
        split_dir = output / f"split_{split_seed:02d}"
        if split_dir.exists():
            raise FileExistsError(f"Output already exists: {split_dir}")
        split_dir.mkdir()
        seed_all(split_seed)
        split_cpu = get_split(args.dataset, y, nclass, split_seed)
        split_cpu = tuple(torch.as_tensor(index, dtype=torch.long).cpu() for index in split_cpu)
        all_indices = torch.cat(split_cpu)
        if (len(all_indices) != len(y) or
                torch.unique(all_indices).numel() != len(y) or
                all_indices.min() < 0 or all_indices.max() >= len(y)):
            raise ValueError(f"Invalid train/validation/test split for seed {split_seed}")
        np.savez_compressed(split_dir / "split.npz", train=split_cpu[0].numpy(),
                            valid=split_cpu[1].numpy(), test=split_cpu[2].numpy())
        split = tuple(index.to(device) for index in split_cpu)
        trial_log = split_dir / "search_trials.jsonl"
        selected = None
        selected_state = None

        def objective(trial):
            nonlocal selected, selected_state
            config = search_space(trial)
            train_seed = split_seed * 100000 + trial.number
            try:
                metrics, state = train_trial(config, data, split, device,
                                             args.epoch, args.patience, train_seed)
                row = {"trial": trial.number, "seed": train_seed,
                       "status": "complete", "config": config, **metrics}
                rank = (metrics["val_accuracy"], -metrics["val_loss"], -trial.number)
                if selected is None or rank > selected[0]:
                    selected = (rank, row)
                    selected_state = state
                value = metrics["val_accuracy"]
            except (RuntimeError, FloatingPointError) as exc:
                row = {"trial": trial.number, "seed": train_seed,
                       "status": "failed", "config": config, "error": str(exc)}
                value = float("-inf")
            with trial_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{args.dataset} split={split_seed} trial={trial.number} "
                  f"status={row['status']} validation={value:.4f}", flush=True)
            return value

        candidate_rng = random.Random(args.search_seed + split_seed)
        candidates = [{name: candidate_rng.choice(choices)
                       for name, choices in SPACE.items()} for _ in range(args.trials)]
        write_json(split_dir / "search_candidates.json", candidates)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.RandomSampler(
                                        seed=args.search_seed + split_seed))
        for candidate in candidates:
            study.enqueue_trial(candidate)
        study.optimize(objective, n_trials=args.trials, gc_after_trial=True)
        if selected is None:
            raise RuntimeError(f"All trials failed for split {split_seed}; see {trial_log}")
        chosen = selected[1]
        model = make_model(chosen["config"], nclass, x.shape[1], device)
        model.load_state_dict(selected_state)
        model.eval()
        with torch.no_grad():
            test_idx = split[2]
            test_accuracy = accuracy(model(*data[:3])[test_idx], data[3][test_idx])
        torch.save(selected_state, split_dir / "best.pt")
        result = {"split_seed": split_seed, "test_accuracy": test_accuracy, **chosen}
        write_json(split_dir / "selected_result.json", result)
        results.append(result)
        print(f"SELECTED split={split_seed} trial={chosen['trial']} "
              f"val={chosen['val_accuracy']:.4f} test={test_accuracy:.4f}", flush=True)

    scores = np.array([row["test_accuracy"] for row in results])
    summary = {"dataset": args.dataset, "model": manifest["model"],
               "splits": len(results), "test_accuracy_mean": float(scores.mean()),
               "test_accuracy_sample_sd": float(scores.std(ddof=1)) if len(scores) > 1 else None,
               "results": results}
    write_json(output / "summary.json", summary)
    print(f"RESULT {args.dataset}: {100 * scores.mean():.2f}% ± "
          f"{100 * scores.std(ddof=1):.2f}%" if len(scores) > 1 else
          f"RESULT {args.dataset}: {100 * scores.mean():.2f}%", flush=True)


if __name__ == "__main__":
    main()
