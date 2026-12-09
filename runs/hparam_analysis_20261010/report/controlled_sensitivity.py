"""Validation-only one-factor scans on three representative datasets.

Anchor: modal complete configuration among the ten validation-selected search
winners; ties: highest mean winner validation score, then canonical config JSON.
Each paired comparison copies identical common-module initial weights and seeds.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from ablations.models import fingerprint, make_reference
from ablations.protocol import accuracy, save_spectral, seed_all, sha256, write_json


GRID = {"k": [1, 2, 3, 5], "num_freq": [4, 8, 16, 32], "num_layers": [1, 2, 3],
        "Omega": [50.0, 100.0], "delta_min": [0.05, 0.25, 0.5]}
ROOT = Path(__file__).resolve().parents[1]


def anchor_config(directory):
    grouped = defaultdict(list)
    for seed in range(1, 11):
        winner = json.loads((directory / f"split_{seed:02d}" / "selected_result.json").read_text())
        grouped[json.dumps(winner["config"], sort_keys=True)].append(winner["val_accuracy"])
    key = min(grouped, key=lambda k: (-len(grouped[k]), -float(np.mean(grouped[k])), k))
    return json.loads(key)


def train(config, reference_state, data, split, seed, epochs, patience, directory, context):
    seed_all(seed)
    model = make_reference(config, data[4], data[2].shape[1])
    state = model.state_dict()
    common = {key: value for key, value in reference_state.items()
              if not key.startswith(("eig_encoder.", "alpha."))}
    state.update(common)
    model.load_state_dict(state)
    common_hash = fingerprint(common)
    model = model.to(data[0].device)
    seed_all(seed)
    save_spectral(model, directory / "spectral_initial.npz")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    best_loss, wait, best_state, best_epoch = float("inf"), 0, None, 0
    started = time.perf_counter()
    with (directory / "train.jsonl").open("w") as handle:
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(*data[:3])
            loss = F.cross_entropy(logits[split[0]], data[3][split[0]])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {context}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                logits = model(*data[:3])
                val_loss = F.cross_entropy(logits[split[1]], data[3][split[1]]).item()
                val_acc = accuracy(logits[split[1]], data[3][split[1]])
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Nonfinite validation loss: {context}")
            handle.write(json.dumps({"epoch": epoch, "train_loss": loss.item(),
                                     "val_loss": val_loss, "val_accuracy": val_acc}) + "\n")
            handle.flush()
            if val_loss < best_loss:
                best_loss, best_epoch, wait = val_loss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_acc = val_acc
            else:
                wait += 1
            if epoch % 200 == 0:
                print(f"EPOCH {context} epoch={epoch} val={val_acc:.4f}", flush=True)
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    save_spectral(model, directory / "spectral_best.npz")
    torch.save(best_state, directory / "best.pt")
    return {"status": "complete", "config": config, "training_seed": seed,
            "common_initial_sha256": common_hash, "val_accuracy": best_val_acc,
            "val_loss": best_loss, "best_epoch": best_epoch, "epochs_ran": epoch,
            "train_seconds": time.perf_counter() - started,
            "spectral_trainable": sum(p.numel() for p in model.eig_encoder.parameters())
                                  + sum(p.numel() for p in model.alpha.parameters()),
            "total_trainable": sum(p.numel() for p in model.parameters()), "test_evaluations": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["cora", "pubmed", "texas"])
    parser.add_argument("--split-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--search-root", type=Path, default=Path("runs/nofo_optuna"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda", type=int, default=0)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for dataset in args.datasets:
        search = (ROOT / args.search_root / dataset).resolve()
        # The Texas search may still be running; its anchor is selected only after
        # all ten validation winners and the final summary have been persisted.
        while not (search / "summary.json").is_file():
            print(f"WAITING_FOR_SEARCH dataset={dataset}", flush=True)
            time.sleep(30)
        manifest = json.loads((search / "manifest.json").read_text())
        for source in ("models/model_DTGFKAN.py", "utils.py"):
            if sha256(ROOT / source) != manifest["sha256"][source]:
                raise ValueError(f"Model source mismatch: {source}")
        base = anchor_config(search)
        directory = output / dataset
        directory.mkdir()
        write_json(directory / "manifest.json", {
            "dataset": dataset, "anchor": base, "grid": GRID, "split_seeds": args.split_seeds,
            "epoch": manifest["epoch"], "patience": manifest["patience"],
            "anchor_rule": "modal validation winner config; ties highest mean validation, then canonical JSON",
            "common_initialization": "copied per split from anchor model; spectral parameters reinitialized",
            "training_seed_rule": "1000000 + split_seed", "test_evaluations": 0,
            "source_search": str(search), "search_manifest": manifest,
            "runner_sha256": sha256(Path(__file__)), "torch": torch.__version__, "status": "running"})
        device = torch.device("cpu" if args.cuda < 0 else f"cuda:{args.cuda}")
        e, u, x, y = torch.load(ROOT / "data" / f"{dataset}.pt", map_location="cpu")
        y = y.argmax(1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)
        data = (e.to(device), u.to(device), x.to(device), y.to(device), int(y.max()) + 1)
        for split_seed in args.split_seeds:
            seed = 1000000 + split_seed
            with np.load(search / f"split_{split_seed:02d}" / "split.npz") as saved:
                split = tuple(torch.as_tensor(saved[key], dtype=torch.long, device=device)
                              for key in ("train", "valid", "test"))
            seed_all(seed)
            reference = make_reference(base, data[4], x.shape[1])
            reference_state = {k: v.detach().cpu().clone() for k, v in reference.state_dict().items()}
            del reference
            cache = {}
            experiments = [("baseline", None, dict(base))]
            for parameter, values in GRID.items():
                for value in values:
                    experiments.append((parameter, value, {**base, parameter: value}))
            for parameter, value, config in experiments:
                key = json.dumps(config, sort_keys=True)
                if key not in cache:
                    run = directory / f"split_{split_seed:02d}" / f"run_{len(cache):02d}"
                    run.mkdir(parents=True)
                    context = f"{dataset} split={split_seed} {parameter}={value}"
                    try:
                        result = train(config, reference_state, data, split, seed,
                                       manifest["epoch"], manifest["patience"], run, context)
                    except Exception:
                        write_json(run / "failure.json", {"traceback": traceback.format_exc()})
                        raise
                    write_json(run / "result.json", result)
                    cache[key] = {**result, "checkpoint": str(run / "best.pt")}
                    print(f"COMPLETE {context} validation={result['val_accuracy']:.4f}", flush=True)
                result = {"dataset": dataset, "split_seed": split_seed,
                          "parameter": parameter, "value": value, **cache[key]}
                rows.append(result)
                write_json(output / "progress.json", rows)
        saved_manifest = json.loads((directory / "manifest.json").read_text())
        saved_manifest["status"] = "complete"
        write_json(directory / "manifest.json", saved_manifest)
        # Release graph tensors before loading the next dataset.
        del data, e, u, x, y, split, reference_state, cache
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(output / "results.json", rows)
    print("CONTROLLED_SENSITIVITY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
