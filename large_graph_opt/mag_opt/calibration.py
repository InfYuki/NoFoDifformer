"""Choose a common prior probability weight on validation, then replay selected runs."""

import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__:
    from . import train as trainer
else:
    import train as trainer


WEIGHTS = (0., .05, .10, .20, .35, .50)


def inputs(args, data, cfg):
    prior_meta_path = args.prior.parent / "metadata.json"
    meta = trainer.read_json(prior_meta_path)
    expected = data["splits"]["train"]
    source = meta["input_sha256"]
    if (meta["label_files_opened"] != ["y_train.npy"] or
            source["train.npy"] != expected["ids_sha256"] or source["y_train.npy"] != expected["labels_sha256"] or
            source["metadata.json"] != trainer.digest(args.cache / "metadata.json")):
        raise ValueError("Prior provenance differs from the official training-only label source")
    folds = meta["folds"]
    if (len(folds) != 6 or {str(f["fold"]) for f in folds} != {"0", "1", "2", "3", "4", "nontrain"} or
            any(f["source_target_intersection"] != 0 for f in folds)):
        raise ValueError("Prior has no matching five-fold out-of-fold provenance")
    prior = trainer.open_array(args.prior.parent, args.prior.name, meta["sha256"][args.prior.name])
    if prior.shape != (data["num_nodes_by_type"]["paper"], data["num_classes"]):
        raise ValueError("Expected a paper-by-class prior")
    identity = trainer.read_json(args.run / "inputs.json")
    module = trainer.model_module()
    checks = dict(cache_metadata_sha256=source["metadata.json"],
                  feature_metadata_sha256=trainer.digest(args.features / "metadata.json"),
                  trainer_sha256=trainer.digest(Path(trainer.__file__)),
                  model_sha256=trainer.digest(Path(module.__file__)),
                  encoder_sha256=trainer.digest(Path(inspect.getfile(module.MultiLayerParamNonHarmonicEncoding))))
    if any(identity[k] != value for k, value in checks.items()) or identity["tokens"] != cfg["tokens"]:
        raise ValueError("Calibration model, features or cache differ from the original run")
    return prior, dict(prior_sha256=meta["sha256"][args.prior.name],
                       prior_metadata_sha256=trainer.digest(prior_meta_path),
                       calibration_sha256=trainer.digest(Path(__file__)), files=trainer.fingerprints(args.run))


def score(logits, prior, labels, weights):
    values = np.array(prior, dtype=np.float32, copy=True)
    if not np.isfinite(logits).all() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Nonfinite logits or invalid prior")
    totals = values.sum(axis=1, keepdims=True)
    np.divide(values, totals, where=totals > 0, out=values)
    empty = (totals == 0).ravel()
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    raw = logits.argmax(axis=1)
    hits, predictions = [], []
    for weight in weights:
        if weight:
            pred = ((1 - weight) * prob + weight * values).argmax(axis=1)
            pred[empty] = raw[empty]
        else:
            pred = raw
        hits.append(int((pred == labels).sum()))
        predictions.append(pred)
    return np.array(hits, dtype=np.int64), predictions, int(empty.sum())


@torch.no_grad()
def replay(net, tables, split, cfg, prior, weights, save_logits=None):
    rows, labels = split
    total = np.zeros(len(weights), dtype=np.int64)
    output = np.empty((len(weights), len(rows)), dtype=np.int32)
    empty = 0
    mapped = None
    if save_logits is not None:
        mapped = np.lib.format.open_memmap(save_logits, mode="w+", dtype=np.float32,
                                         shape=(len(rows), prior.shape[1]))
    for start in range(0, len(rows), cfg["batch_size"]):
        sl = slice(start, min(start + cfg["batch_size"], len(rows)))
        logits = trainer.forward(net, tables, rows[sl], cfg).cpu().numpy()
        if mapped is not None:
            mapped[sl] = logits
        local, preds, zero = score(logits, prior[rows[sl].cpu().numpy()], labels[sl].cpu().numpy(), weights)
        total += local
        output[:, sl] = preds
        empty += zero
    if mapped is not None:
        mapped.flush()
        del mapped
    return total.tolist(), output, empty


def grid_summary(records):
    if not records or len({r["seed"] for r in records}) != len(records):
        raise ValueError("Expected one validation result per distinct seed")
    shared = ("model_settings", "prior_sha256", "prior_metadata_sha256", "calibration_sha256",
              "feature_metadata_sha256", "count", "weights")
    if any(r[k] != records[0][k] for r in records for k in shared):
        raise ValueError("Pool only the same treatment, grid, dataset and prior across seeds")
    if records[0]["weights"] != list(WEIGHTS):
        raise ValueError("Validation grid differs from the prespecified grid")
    totals = np.asarray([r["hits"] for r in records], dtype=np.int64).sum(axis=0)
    index = int(np.argmax(totals))
    return dict(weights=list(WEIGHTS), total_hits=totals.tolist(), total_count=sum(r["count"] for r in records),
                winner_weight=WEIGHTS[index], seeds=[r["seed"] for r in records])


def lock(args):
    records, entries = [], []
    for run in args.runs:
        record = trainer.read_json(run / "validation.json")
        if trainer.digest(run / "valid_logits.npy") != record["valid_logits_sha256"]:
            raise ValueError("Validation logits differ from their calibration record")
        records.append(record)
        entries.append(dict(seed=record["seed"], run=record["run"], checkpoint_sha256=record["files"]["best.pt"],
                            validation_sha256=trainer.digest(run / "validation.json")))
    result = dict(**grid_summary(records), checkpoints=entries,
                  criterion="Pooled validation hits across seeds, smallest weight on ties")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result), flush=True)


def main(args):
    if args.action == "lock":
        return lock(args)
    out = args.out
    if args.action == "valid" and out.exists():
        raise FileExistsError(f"Validation needs a fresh output directory: {out}")
    if args.action == "test":
        manifest = trainer.read_json(args.lock)
        record = trainer.read_json(out / "validation.json")
        sha = trainer.digest(out / "validation.json")
        entries = [e for e in manifest["checkpoints"] if e["validation_sha256"] == sha]
        if (len(entries) != 1 or entries[0]["checkpoint_sha256"] != record["files"]["best.pt"]
                or manifest["weights"] != list(WEIGHTS)
                or manifest["winner_weight"] != WEIGHTS[int(np.argmax(manifest["total_hits"]))]
                or trainer.digest(out / "valid_logits.npy") != record["valid_logits_sha256"]):
            raise ValueError("Calibration validation or selected weight differs from the lock")
    data, feat = trainer.read_metadata(args)
    cfg = trainer.read_json(args.run / "config.json")
    prior, identity = inputs(args, data, cfg)
    if args.action == "test" and any(record[k] != v for k, v in identity.items()):
        raise ValueError("Prior, model or calibration source differs from the selection lock")
    device = trainer.device_setup(args.device, cfg["seed"])
    tables = trainer.load_tables(args, cfg, data, feat, device)
    net = trainer.build(cfg, data, feat, device)
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["config"] != cfg:
        raise ValueError("Checkpoint differs from its configuration")
    net.load_state_dict(checkpoint["state"], strict=True)
    net.eval()
    valid = trainer.load_split(args, "valid", data, device)
    raw = np.load(args.run / "valid_predictions.npy", allow_pickle=False)
    if args.action == "valid":
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=out.name + "-", dir=out.parent) as temp:
            stage = Path(temp) / "calibration"
            stage.mkdir()
            path = stage / "valid_logits.npy"
            hits, preds, empty = replay(net, tables, valid, cfg, prior, WEIGHTS, save_logits=path)
            if not np.array_equal(raw, preds[0]) or hits[0] != checkpoint["valid"]["hits"]:
                raise ValueError("Original validation predictions failed replay")
            result = dict(**identity, seed=cfg["seed"], run=args.run.name, epoch=checkpoint["epoch"],
                          count=len(raw), hits=hits, weights=list(WEIGHTS), no_prior_rows=empty,
                          validation_ids_sha256=data["splits"]["valid"]["ids_sha256"],
                          feature_metadata_sha256=trainer.digest(args.features / "metadata.json"),
                          model_settings={k: v for k, v in cfg.items() if k != "seed"},
                          valid_logits_sha256=trainer.digest(path))
            trainer.write_json(stage / "validation.json", result)
            stage.rename(out)
        print(json.dumps(result), flush=True)
        return
    weight = manifest["winner_weight"]
    hits, preds, _ = replay(net, tables, valid, cfg, prior, [0., weight])
    if not np.array_equal(raw, preds[0]) or hits != [record["hits"][0], record["hits"][WEIGHTS.index(weight)]]:
        raise ValueError("Original or selected validation score failed replay")
    test_set = trainer.load_split(args, "test", data, device)
    counts, preds, empty = replay(net, tables, test_set, cfg, prior, [weight])
    path = out / "test_predictions.npy"
    trainer.save_predictions(path, torch.from_numpy(preds[0]))
    n = len(test_set[0])
    result = dict(hits=counts[0], count=n, accuracy=counts[0] / n, seed=cfg["seed"], epoch=checkpoint["epoch"],
                  winner_weight=weight, no_prior_rows=empty, validation_replay=dict(hits=hits[1], count=len(raw)),
                  prior_sha256=identity["prior_sha256"], checkpoint_sha256=identity["files"]["best.pt"],
                  lock_sha256=trainer.digest(args.lock), predictions_sha256=trainer.digest(path))
    trainer.write_json(out / "test.json", result)
    print(json.dumps(result), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name in ("valid", "test"):
        sub = commands.add_parser(name)
        for arg in ("cache", "features", "run", "prior", "out"):
            sub.add_argument("--" + arg, type=Path, required=True)
        sub.add_argument("--device", default="npu:0")
        if name == "test":
            sub.add_argument("--lock", type=Path, required=True)
    sub = commands.add_parser("lock")
    sub.add_argument("--runs", nargs="+", type=Path, required=True, help="Validation calibration directories")
    sub.add_argument("--out", type=Path, required=True)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
