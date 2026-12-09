"""Repeated outer holdout evaluation with test labels hidden during selection.

Each outer split performs a fresh random search, reruns its top configurations,
selects one by validation metrics, and evaluates the outer test set once.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from scripts.tune_nofo import (DATASETS, ROOT, SPACE, accuracy, make_model,
                               seed_all, train_trial, write_json)
from utils import get_split


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--outer-seeds", type=int, nargs="+", default=list(range(101, 111)))
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--search-seed", type=int, default=3030)
    parser.add_argument("--epoch", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.trials < args.top_k or min(args.top_k, args.repeats, args.epoch, args.patience) < 1:
        parser.error("trials >= top-k and all counts must be positive")
    if len(set(args.outer_seeds)) != len(args.outer_seeds):
        parser.error("outer seeds must be unique")
    if args.output_dir is None:
        args.output_dir = Path("runs/nofo_nested") / args.dataset
    return args


def score_key(row):
    return (-row["val_accuracy"], row["val_loss"], row["trial"])


def main():
    args = arguments()
    output_dir = (ROOT / args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")
    data_path = ROOT / "data" / f"{args.dataset}.pt"
    device = torch.device("cpu" if args.cuda < 0 else f"cuda:{args.cuda}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --cuda -1 for CPU")
    e, u, x, y = torch.load(data_path, map_location="cpu")
    y = y.argmax(dim=1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)
    nclass = int(y.max().item()) + 1
    data = (e.to(device), u.to(device), x.to(device), y.to(device), nclass)

    output_dir.mkdir(parents=True)
    write_json(output_dir / "manifest.json", {
        "dataset": args.dataset, "model": "models.model_DTGFKAN.GrokFormer_KAN",
        "outer_seeds": args.outer_seeds, "trials": args.trials,
        "top_k": args.top_k, "repeats": args.repeats,
        "search_seed": args.search_seed, "epoch": args.epoch,
        "patience": args.patience,
        "selection": "outer test hidden; random search top-k by validation, then choose by repeated mean validation accuracy and loss",
        "test_rule": "one evaluation per outer split, after configuration selection and final retraining",
        "prior_test_ranked_top3_used": False,
        "sha256": {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
                   for path in (data_path, ROOT / "models/model_DTGFKAN.py",
                                ROOT / "scripts/nested_eval.py", ROOT / "scripts/tune_nofo.py",
                                ROOT / "utils.py")},
    })
    outer_results = []

    for outer_seed in args.outer_seeds:
        outer_dir = output_dir / f"outer_{outer_seed}"
        outer_dir.mkdir()
        seed_all(outer_seed)
        split_cpu = tuple(torch.as_tensor(index, dtype=torch.long).cpu()
                          for index in get_split(args.dataset, y, nclass, outer_seed))
        all_indices = torch.cat(split_cpu)
        if (len(all_indices) != len(y) or
                torch.unique(all_indices).numel() != len(y) or
                all_indices.min() < 0 or all_indices.max() >= len(y)):
            raise ValueError(f"Invalid outer split for seed {outer_seed}")
        np.savez_compressed(outer_dir / "split.npz", train=split_cpu[0].numpy(),
                            valid=split_cpu[1].numpy(), test=split_cpu[2].numpy())
        split = tuple(index.to(device) for index in split_cpu)

        rng = random.Random(args.search_seed + outer_seed)
        candidates = [{name: rng.choice(values) for name, values in SPACE.items()}
                      for _ in range(args.trials)]
        write_json(outer_dir / "search_candidates.json", candidates)
        search_rows = []
        for trial_id, config in enumerate(candidates):
            training_seed = outer_seed * 100000 + trial_id
            try:
                metrics, _ = train_trial(config, data, split, device,
                                         args.epoch, args.patience, training_seed)
                row = {"trial": trial_id, "status": "complete",
                       "seed": training_seed, "config": config, **metrics}
                search_rows.append(row)
            except (RuntimeError, FloatingPointError) as exc:
                row = {"trial": trial_id, "status": "failed",
                       "seed": training_seed, "config": config, "error": str(exc)}
            with (outer_dir / "search_trials.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"outer={outer_seed} trial={trial_id} status={row['status']} "
                  f"val={row.get('val_accuracy', float('nan')):.4f}", flush=True)

        search_rows.sort(key=score_key)
        top = []
        seen = set()
        for row in search_rows:
            key = json.dumps(row["config"], sort_keys=True)
            if key not in seen:
                top.append(row)
                seen.add(key)
            if len(top) == args.top_k:
                break
        if len(top) < args.top_k:
            raise RuntimeError(f"Only {len(top)} valid configurations for outer {outer_seed}")

        comparison = []
        for rank, candidate in enumerate(top, 1):
            repeat_rows = []
            for repeat in range(args.repeats):
                training_seed = outer_seed * 1000000 + rank * 100 + repeat
                metrics, _ = train_trial(candidate["config"], data, split, device,
                                         args.epoch, args.patience, training_seed)
                repeat_rows.append({"repeat": repeat, "seed": training_seed, **metrics})
            comparison.append({
                "rank": rank, "source_trial": candidate["trial"],
                "config": candidate["config"], "repeats": repeat_rows,
                "mean_val_accuracy": float(np.mean([r["val_accuracy"] for r in repeat_rows])),
                "mean_val_loss": float(np.mean([r["val_loss"] for r in repeat_rows])),
            })
        write_json(outer_dir / "top_configs.json", comparison)
        selected = min(comparison, key=lambda row: (-row["mean_val_accuracy"],
                                                    row["mean_val_loss"], row["rank"]))
        write_json(outer_dir / "selection.json", selected)

        final_seed = outer_seed * 1000000 + 999
        metrics, state = train_trial(selected["config"], data, split, device,
                                     args.epoch, args.patience, final_seed)
        seed_all(final_seed)
        model = make_model(selected["config"], nclass, x.shape[1], device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            test_idx = split[2]
            test_accuracy = accuracy(model(*data[:3])[test_idx], data[3][test_idx])
        torch.save(state, outer_dir / "best.pt")
        result = {"outer_seed": outer_seed, "selected_rank": selected["rank"],
                  "selected_trial": selected["source_trial"],
                  "config": selected["config"], "final_seed": final_seed,
                  "test_accuracy": test_accuracy, **metrics}
        write_json(outer_dir / "result.json", result)
        outer_results.append(result)
        print(f"OUTER {outer_seed}: selected_rank={selected['rank']} "
              f"test={test_accuracy:.4f}", flush=True)

    scores = np.array([row["test_accuracy"] for row in outer_results])
    summary = {"dataset": args.dataset, "outer_runs": len(scores),
               "mean_test_accuracy": float(scores.mean()),
               "sample_sd_test_accuracy": float(scores.std(ddof=1)) if len(scores) > 1 else None,
               "results": outer_results}
    write_json(output_dir / "summary.json", summary)
    print(f"NESTED RESULT {args.dataset}: {100*scores.mean():.2f}% +/- "
          f"{100*scores.std(ddof=1):.2f}%", flush=True)


if __name__ == "__main__":
    main()
