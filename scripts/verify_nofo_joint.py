"""Replay the 30 frozen joint-search confirmation checkpoints for a dataset."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ablations.protocol import DATASETS, ROOT, accuracy, sha256, seed_all
from scripts.train_nofo_candidates import model_for, read, write
from scripts.tune_nofo_joint import (CHANGES, CONFIRM, FAMILIES, load_inputs,
                                     verify_global_freeze, writer_lock)
from scripts.verify_nofo_confirmation import archive_predictions


def audit_family(root, dataset, family, locks, data_digest, upstream_digest):
    folder = root / dataset / family
    protocol = read(folder / "protocol.json")
    frozen = read(folder / "frozen.json")
    arms = CHANGES if family == "modified" else (family,)
    if (protocol["dataset"] != dataset or protocol["family"] != family
            or protocol["data_sha256"] != data_digest or protocol["upstream_sha256"] != upstream_digest
            or frozen["confirm_seeds"] != CONFIRM or frozen["arm"] not in arms
            or read(folder / "global_freeze.json") != locks):
        raise ValueError("Frozen joint-search provenance mismatch: %s" % folder)
    for name, digest in protocol["source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Training source no longer matches the freeze: %s" % name)
    return frozen


@torch.no_grad()
def replay_one(input_dir, audit_dir, family, seed, frozen, inputs, provenance):
    graph, y, splits, grok = inputs
    indices, hashes = splits[seed]
    result = read(input_dir / "result.json")
    checkpoint = input_dir / "best.pt"
    if (result["seed"] != seed or result["config"] != frozen["config"]
            or result["arm"] != frozen["arm"] or result["split_hashes"] != hashes
            or result["lr_scale"] != 1.0):
        raise ValueError("Confirmation result is not the frozen job: %s" % input_dir)
    identity = dict(provenance, family=family, seed=seed, arm=frozen["arm"],
                    trial=frozen["trial"], split_hashes=hashes,
                    result_sha256=sha256(input_dir / "result.json"),
                    checkpoint_sha256=sha256(checkpoint))
    prefix = "%s_%d" % (family, seed)
    prediction_path = audit_dir / (prefix + "_predictions.npz")
    record_path = audit_dir / (prefix + ".json")
    if record_path.exists():
        previous = read(record_path)
        if previous["identity"] != identity:
            raise ValueError("Audit identity changed: %s" % record_path)
        if prediction_path.exists() and sha256(prediction_path) == previous["predictions_sha256"]:
            return previous

    seed_all(seed)
    net = model_for(frozen["arm"], frozen["config"], int(y.max()) + 1,
                    graph[2].size(1), y.device, grok)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    net.eval()
    parameters = sum(p.numel() for p in net.parameters())
    if parameters != result["parameters"]:
        raise ValueError("Checkpoint parameter count mismatch: %s" % checkpoint)
    logits = net(*graph)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite replay logits: %s" % checkpoint)
    arrays, metrics = {}, {}
    for name, ix in zip(("train", "val", "test"), indices):
        scores, truth = logits[ix], y[ix]
        metrics[name + "_accuracy"] = accuracy(scores, truth)
        metrics[name + "_loss"] = F.cross_entropy(scores, truth).item()
        arrays[name + "_indices"] = ix.cpu().numpy()
        arrays[name + "_labels"] = truth.cpu().numpy()
        arrays[name + "_predictions"] = scores.argmax(-1).cpu().numpy()
    for name in ("val_accuracy", "test_accuracy"):
        if metrics[name] != result[name]:
            raise ValueError("%s mismatch at %s: %s vs %s" %
                             (name, checkpoint, metrics[name], result[name]))
    if not math.isclose(metrics["val_loss"], result["val_loss"], rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("Validation CE mismatch at %s: %s vs %s" %
                         (checkpoint, metrics["val_loss"], result["val_loss"]))
    archive_predictions(prediction_path, arrays)
    record = dict(metrics, identity=identity, family=family, arm=frozen["arm"], seed=seed,
                  trial=frozen["trial"], epoch=result["epoch"], parameters=parameters,
                  predictions=prediction_path.name, predictions_sha256=sha256(prediction_path))
    write(record_path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/nofo_joint")
    parser.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    parser.add_argument("--audit-dir", type=Path, help="defaults to OUTPUT/replay")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    audit_dir = (args.audit_dir or args.output / "replay") / args.dataset
    audit_dir.mkdir(parents=True, exist_ok=True)
    locks = verify_global_freeze(args.output)
    provenance = dict(dataset=args.dataset, device=args.device, torch_version=str(torch.__version__),
                      verifier_sha256=sha256(Path(__file__)),
                      archive_helper_sha256=sha256(ROOT / "scripts/verify_nofo_confirmation.py"),
                      data_sha256=sha256(ROOT / "data" / (args.dataset + ".pt")),
                      upstream_sha256=sha256(args.archive / "upstream/model.py"))
    with writer_lock(audit_dir):
        jobs = {}
        for family in FAMILIES:
            jobs[family] = audit_family(args.output, args.dataset, family, locks,
                                        provenance["data_sha256"], provenance["upstream_sha256"])
        inputs = load_inputs(args.dataset, args.device, args.archive, CONFIRM)
        records = []
        for seed in CONFIRM:
            for family, frozen in jobs.items():
                source = args.output / args.dataset / family / "confirm" / str(seed)
                origin = dict(provenance, frozen_sha256=locks[args.dataset + "/" + family])
                records.append(replay_one(source, audit_dir, family, seed, frozen, inputs, origin))
            print(args.dataset, seed, "verified", flush=True)
        write(audit_dir / "summary.json", dict(provenance, checkpoint_count=len(records),
                                               global_freeze=locks, records=records))


if __name__ == "__main__":
    main()
