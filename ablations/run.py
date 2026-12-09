"""Run controlled ablations or separately retuned, validation-only searches."""

import argparse
import csv
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from nofo_device import accelerator_backend, add_device_arguments, device_from_args
from ablations.models import VARIANTS, fingerprint, make_reference, make_variant
from ablations.protocol import (DATASETS, ROOT, accuracy, get_split, read_config, resolve,
                                save_spectral, seed_all, sha256, validate_config, write_json)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol", choices=("controlled", "retuned"), default="controlled")
    parser.add_argument("--candidates", type=Path, help="Retuned only: JSON list of full configs, same budget for every variant")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--split-dir", type=Path, help="Read existing split_XX/split.npz; otherwise save generated paired splits")
    parser.add_argument("--matched-layers", type=int, default=2)
    parser.add_argument("--training-seed-offset", type=int, default=1000000)
    add_device_arguments(parser)
    parser.add_argument("--epoch", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must be a fresh directory")
    args = parser.parse_args()
    if min(args.epoch, args.patience) < 1 or args.matched_layers < 2:
        parser.error("epoch/patience must be positive and matched-layers >= 2")
    if (not args.split_seeds or len(set(args.split_seeds)) != len(args.split_seeds)
            or any(s < 0 or s + args.training_seed_offset >= 2**32 for s in args.split_seeds)
            or args.training_seed_offset < 0):
        parser.error("unique nonnegative seeds and training seeds below 2**32 are required")
    if len(set(args.variants)) != len(args.variants):
        parser.error("variants must be unique")
    if (args.protocol == "retuned") != (args.candidates is not None):
        parser.error("--candidates is required exactly when --protocol retuned")
    return args


def build(config, data, variant, args, seed):
    seed_all(seed, data[0].device)
    reference = make_reference(config, data[4], data[2].shape[1])
    model, metadata = make_variant(reference, config, variant, args.matched_layers)
    return model.to(data[0].device), metadata


def train(model, config, data, split, args, directory, seed):
    # Re-seed after construction: architecture-dependent RNG draws cannot shift dropout streams.
    seed_all(seed, data[0].device)
    save_spectral(model, directory / "spectral_initial.npz")
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=config["lr"], weight_decay=config["weight_decay"])
    best_loss, best_epoch, wait = float("inf"), 0, 0
    start = time.perf_counter()
    with (directory / "train.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epoch + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(*data[:3])
            loss = F.cross_entropy(logits[split[0]], data[3][split[0]])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                logits = model(*data[:3])
                val_loss = F.cross_entropy(logits[split[1]], data[3][split[1]]).item()
                val_acc = accuracy(logits[split[1]], data[3][split[1]])
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Nonfinite validation loss at epoch {epoch}")
            log.write(json.dumps({"epoch": epoch, "train_loss": loss.item(),
                                  "val_loss": val_loss, "val_accuracy": val_acc}) + "\n")
            log.flush()
            if val_loss < best_loss:
                best_loss, best_epoch, wait = val_loss, epoch, 0
                best_val_acc = val_acc
                torch.save({name: tensor.detach().cpu().clone()
                            for name, tensor in model.state_dict().items()}, directory / "best.pt")
            else:
                wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(torch.load(directory / "best.pt", map_location=data[0].device))
    save_spectral(model, directory / "spectral_best.npz")
    return {"val_loss": best_loss, "val_accuracy": best_val_acc, "best_epoch": best_epoch,
            "epochs_ran": epoch, "train_seconds": time.perf_counter() - start}


def main():
    args = arguments()
    config_path = resolve(args.config)
    config = read_config(config_path)
    configs = [config]
    if args.candidates:
        raw = json.loads(resolve(args.candidates).read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("Candidates must be a nonempty list of complete configurations")
        configs = [validate_config(c) for c in raw]
    output = resolve(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    device = device_from_args(args)
    backend = accelerator_backend(device)
    data_path = ROOT / "data" / f"{args.dataset}.pt"
    e, u, x, y = torch.load(data_path, map_location="cpu")
    y = (y.argmax(dim=1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)).long()
    nclass = int(y.max()) + 1
    if (e.ndim != 1 or u.shape != (len(y), len(e)) or x.ndim != 2 or x.shape[0] != len(y)
            or y.min() < 0 or not all(torch.isfinite(t).all() for t in (e, u, x))):
        raise ValueError("Expected finite (e[r], U[N,r], x[N,F], y[N]) cached data")
    if any(c["nheads"] > nclass for c in configs):
        raise ValueError("The implemented norm=none attention requires nheads <= nclass")
    data = (e.to(device), u.to(device), x.to(device), y.to(device), nclass)
    output.mkdir(parents=True)
    source_paths = [ROOT / "models/model_DTGFKAN.py", ROOT / "models/__init__.py", ROOT / "utils.py", ROOT / "nofo_device.py",
                    *sorted((ROOT / "ablations").glob("*.py"))]
    snapshot = output / "source"
    snapshot.mkdir()
    for path in source_paths:
        dest = snapshot / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    manifest = {
        "dataset": args.dataset, "protocol": args.protocol, "variants": args.variants,
        "split_seeds": args.split_seeds, "training_seed_offset": args.training_seed_offset,
        "epoch": args.epoch, "patience": args.patience, "matched_layers": args.matched_layers,
        "config": config, "candidates": configs, "config_sha256": sha256(config_path),
        "candidate_file_sha256": sha256(resolve(args.candidates)) if args.candidates else None,
        "data_sha256": sha256(data_path), "source_sha256": {
            path.relative_to(ROOT).as_posix(): sha256(path) for path in source_paths},
        "split_source": str(resolve(args.split_dir)) if args.split_dir else "utils.get_split ordinary-dataset algorithm",
        "started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "device": str(device), "cuda": torch.version.cuda,
        "device_name": backend.get_device_name(device) if backend is not None else platform.processor(),
        "cudnn_deterministic": True if device.type == "cuda" else None,
        "cudnn_benchmark": False if device.type == "cuda" else None,
        "model": "models.model_DTGFKAN.GrokFormer_KAN",
        "attention": "Diff_MultiHeadAttention_Optimized (implemented linear Q(K^T V))",
        "checkpoint_rule": "minimum validation cross entropy",
        "candidate_rule": "per split: max validation accuracy, min validation loss, earliest candidate",
        "test_rule": "once for selected checkpoint only", "status": "running",
        "regularization": "cross entropy + Adam weight_decay; no extra encoder weight_penalty, matching existing trainer",
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "config.json", config)
    all_rows = []
    for split_seed in args.split_seeds:
        split_dir = output / "splits" / f"split_{split_seed:02d}"
        split_dir.mkdir(parents=True)
        split_cpu = get_split(y, nclass, split_seed, resolve(args.split_dir) if args.split_dir else None)
        np.savez_compressed(split_dir / "split.npz", **{name: a.numpy() for name, a in
                            zip(("train", "valid", "test"), split_cpu)})
        split_hash = fingerprint(dict(zip(("train", "valid", "test"), split_cpu)))
        write_json(split_dir / "counts.json", {name: {"total": len(a),
            "per_class": torch.bincount(y[a], minlength=nclass).tolist()}
            for name, a in zip(("train", "valid", "test"), split_cpu)})
        split = tuple(a.to(device) for a in split_cpu)
        training_seed = args.training_seed_offset + split_seed
        for variant in args.variants:
            run_dir = output / variant / f"split_{split_seed:02d}"
            run_dir.mkdir(parents=True)
            trials = []
            # Identical candidate list/order/budget across variants. Each candidate
            # copies the same common-module initialization for this split/seed.
            for trial, candidate in enumerate(configs):
                directory = run_dir / f"trial_{trial:03d}"
                directory.mkdir()
                write_json(directory / "config.json", candidate)
                try:
                    model, counts = build(candidate, data, variant, args, training_seed)
                    write_json(directory / "initialization.json", counts)
                    metrics = train(model, candidate, data, split, args, directory, training_seed)
                    row = {"trial": trial, "status": "complete", "config": candidate,
                           **counts, **metrics}
                    del model
                except Exception as exc:
                    row = {"trial": trial, "status": "failed", "config": candidate,
                           "error": str(exc), "traceback": traceback.format_exc()}
                    write_json(directory / "validation.json", row)
                    # Never silently discard failures or give one variant replacement trials.
                    write_json(run_dir / "failure.json", row)
                    manifest["status"] = "failed"
                    write_json(output / "manifest.json", manifest)
                    raise
                write_json(directory / "validation.json", row)
                trials.append(row)
                print(f"{args.dataset} {variant} split={split_seed} trial={trial} val={row['val_accuracy']:.4f}", flush=True)
            chosen = max(trials, key=lambda r: (r["val_accuracy"], -r["val_loss"], -r["trial"]))
            directory = run_dir / f"trial_{chosen['trial']:03d}"
            model, _ = build(chosen["config"], data, variant, args, training_seed)
            model.load_state_dict(torch.load(directory / "best.pt", map_location=device))
            model.eval()
            with torch.no_grad():
                test_logits = model(*data[:3])[split[2]]
                test_accuracy = accuracy(test_logits, data[3][split[2]])
            np.savez_compressed(run_dir / "test_predictions.npz", indices=split_cpu[2].numpy(),
                                logits=test_logits.cpu().numpy(), labels=y[split_cpu[2]].numpy())
            result = {"dataset": args.dataset, "protocol": args.protocol, "variant": variant,
                      "split_seed": split_seed, "training_seed": training_seed,
                      "split_sha256": split_hash, "test_accuracy": test_accuracy,
                      "data_sha256": manifest["data_sha256"],
                      "source_sha256": manifest["source_sha256"],
                      "test_evaluations": 1, **chosen}
            write_json(run_dir / "result.json", result)
            all_rows.append(result)
            del model, test_logits
            print(f"SELECTED {variant} split={split_seed} test={100*test_accuracy:.2f}%", flush=True)
    write_json(output / "results.json", all_rows)
    scalar_fields = [name for name, value in all_rows[0].items() if not isinstance(value, (dict, list))]
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
