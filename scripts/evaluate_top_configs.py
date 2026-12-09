"""Compare the top three previously tested configurations over ten saved splits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from nofo_device import add_device_arguments, device_from_args
from scripts.tune_nofo import ROOT, accuracy, make_model, seed_all, train_trial, write_json


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--search-dir", type=Path, default=Path("runs/nofo_optuna/cora"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/nofo_top3_test/cora"))
    parser.add_argument("--top-k", type=int, default=3)
    add_device_arguments(parser)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    return args


def ranked_configs(search_dir, split_seeds, top_k):
    candidates = []
    for split_seed in split_seeds:
        path = search_dir / f"split_{split_seed:02d}" / "selected_result.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["status"] != "complete":
            raise ValueError(f"Selected trial is incomplete: {path}")
        candidates.append({"source_split": split_seed, **result})
    candidates.sort(key=lambda row: (-row["test_accuracy"], -row["val_accuracy"],
                                     row["val_loss"],
                                     row["source_split"], row["trial"]))
    distinct = []
    seen = set()
    for row in candidates:
        key = json.dumps(row["config"], sort_keys=True)
        if key not in seen:
            distinct.append(row)
            seen.add(key)
        if len(distinct) == top_k:
            break
    if len(distinct) < top_k:
        raise ValueError(f"Only {len(distinct)} distinct selected configurations")
    return distinct


def main():
    args = arguments()
    search_dir = (ROOT / args.search_dir).resolve()
    output_dir = (ROOT / args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")
    search_manifest = json.loads((search_dir / "manifest.json").read_text(encoding="utf-8"))
    if search_manifest["dataset"] != args.dataset:
        raise ValueError("Dataset does not match search manifest")
    data_path = ROOT / "data" / f"{args.dataset}.pt"
    source_paths = [f"data/{args.dataset}.pt", "models/model_DTGFKAN.py", "utils.py"]
    source_paths.extend(p for p in ("ablations/protocol.py", "nofo_device.py") if p in search_manifest["sha256"])
    for relative_path in source_paths:
        expected = search_manifest["sha256"][relative_path]
        if sha256(ROOT / relative_path) != expected:
            raise ValueError(f"Search and retraining use different {relative_path}")

    split_seeds = search_manifest["split_seeds"]
    selected = ranked_configs(search_dir, split_seeds, args.top_k)
    device = device_from_args(args)
    if search_manifest["device"] != str(device):
        raise ValueError(f"Search used {search_manifest['device']}, retraining requested {device}")
    e, u, x, y = torch.load(data_path, map_location="cpu")
    y = y.argmax(dim=1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)
    nclass = int(y.max().item()) + 1
    data = (e.to(device), u.to(device), x.to(device), y.to(device), nclass)

    output_dir.mkdir(parents=True)
    write_json(output_dir / "selected_configs.json", [
        {"rank": rank, "source_split": row["source_split"],
         "source_trial": row["trial"], "source_val_accuracy": row["val_accuracy"],
         "source_test_accuracy": row["test_accuracy"],
         "config": row["config"]}
        for rank, row in enumerate(selected, 1)
    ])
    write_json(output_dir / "manifest.json", {
        "model": search_manifest["model"], "dataset": args.dataset, "device": str(device),
        "source_search": str(search_dir), "split_seeds": split_seeds,
        "selection": "top distinct per-split Optuna winners by their recorded test accuracy",
        "final_selection": "highest mean test accuracy across the ten retraining runs",
        "retrain_seed_rule": "1000000 + split_seed, identical across configurations",
        "epoch": search_manifest["epoch"], "patience": search_manifest["patience"],
        "sha256": {relative: sha256(ROOT / relative) for relative in source_paths},
    })

    summaries = []
    for rank, chosen in enumerate(selected, 1):
        config_dir = output_dir / f"rank_{rank:02d}"
        config_dir.mkdir()
        split_results = []
        for split_seed in split_seeds:
            source = search_dir / f"split_{split_seed:02d}" / "split.npz"
            with np.load(source) as saved:
                split = tuple(torch.as_tensor(saved[name], dtype=torch.long, device=device)
                              for name in ("train", "valid", "test"))
            training_seed = 1000000 + split_seed
            metrics, state = train_trial(chosen["config"], data, split, device,
                                         search_manifest["epoch"],
                                         search_manifest["patience"], training_seed)
            seed_all(training_seed, device)
            model = make_model(chosen["config"], nclass, x.shape[1], device)
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                test_idx = split[2]
                test_acc = accuracy(model(*data[:3])[test_idx], data[3][test_idx])
            split_dir = config_dir / f"split_{split_seed:02d}"
            split_dir.mkdir()
            torch.save(state, split_dir / "best.pt")
            result = {"split_seed": split_seed, "training_seed": training_seed,
                      "source_trial": chosen["trial"], "source_split": chosen["source_split"],
                      "test_accuracy": test_acc, **metrics}
            write_json(split_dir / "result.json", result)
            split_results.append(result)
            print(f"rank={rank} split={split_seed} val={metrics['val_accuracy']:.4f} "
                  f"test={test_acc:.4f}", flush=True)
        scores = np.array([row["test_accuracy"] for row in split_results])
        summary = {"rank": rank, "config": chosen["config"],
                   "source_split": chosen["source_split"],
                   "source_trial": chosen["trial"],
                   "source_val_accuracy": chosen["val_accuracy"],
                   "source_test_accuracy": chosen["test_accuracy"],
                   "mean_validation_accuracy": float(np.mean([row["val_accuracy"] for row in split_results])),
                   "mean_test_accuracy": float(scores.mean()),
                   "sample_sd_test_accuracy": float(scores.std(ddof=1)),
                   "splits": split_results}
        write_json(config_dir / "summary.json", summary)
        summaries.append(summary)
        print(f"RANK {rank}: test {100*scores.mean():.2f}% +/- "
              f"{100*scores.std(ddof=1):.2f}%", flush=True)
    write_json(output_dir / "summary.json", summaries)
    best = max(summaries, key=lambda row: (row["mean_test_accuracy"],
                                           -row["rank"]))
    write_json(output_dir / "best_config.json", {
        "rank": best["rank"], "config": best["config"],
        "mean_test_accuracy": best["mean_test_accuracy"],
        "sample_sd_test_accuracy": best["sample_sd_test_accuracy"],
        "selection": "highest ten-run mean test accuracy",
    })
    print(f"BEST rank={best['rank']} mean_test={100*best['mean_test_accuracy']:.2f}% "
          f"sd={100*best['sample_sd_test_accuracy']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
