"""Estimate time-shift priors from training years and select a common correction on validation."""

import argparse
from contextlib import ExitStack
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from large_graph_opt.mag.prepare import Source
if __package__:
    from . import calibration, train
else:
    import calibration
    import train


CLASSES = 349
YEAR_FILE = "raw/node-feat/paper/node_year.csv.gz"
WINDOWS = (2, 4)
ETAS = (.25, .5, .75, 1.)
GRID = [dict(years=0, eta=0.)] + [dict(years=w, eta=e) for e in ETAS for w in WINDOWS]


def new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fit(args):
    data = train.read_json(args.cache / "metadata.json")
    if (data["dataset"], data["split"], data["num_classes"]) != ("ogbn-mag", "time", CLASSES):
        raise ValueError("Expected the official MAG venue time split")
    split = data["splits"]["train"]
    ids, y = train.load_split(args, "train", data, torch.device("cpu"))
    archive_sha = train.digest(args.zip)
    if archive_sha != data["source_zip_sha256"]:
        raise ValueError("Year archive differs from the original dataset")
    with ExitStack() as stack:
        source = Source(args.zip, stack)
        frame = source.read(YEAR_FILE, header=None, dtype=np.int64)
    if frame.shape != (data["num_nodes_by_type"]["paper"], 1):
        raise ValueError("Unexpected raw year table shape")
    years = frame.to_numpy().ravel()[ids.numpy()]
    if (int(years.min()), int(years.max())) != (split["year_min"], split["year_max"]):
        raise ValueError("Training years differ from the official split")
    annual = {str(int(year)): np.bincount(y.numpy()[years == year], minlength=CLASSES).tolist()
              for year in np.unique(years)}
    result = dict(annual_counts=annual, smoothing_per_class=1, windows=list(WINDOWS),
                  classes=CLASSES, train_count=len(years), archive_sha256=archive_sha, year_member=YEAR_FILE,
                  train_ids_sha256=split["ids_sha256"], train_labels_sha256=split["labels_sha256"],
                  cache_metadata_sha256=train.digest(args.cache / "metadata.json"), label_files_opened=["y_train.npy"],
                  temporal_sha256=train.digest(Path(__file__)))
    new_json(args.out, result)
    print(json.dumps({k: sum(v) for k, v in annual.items()}), flush=True)


def log_ratios(history):
    annual = {int(year): np.asarray(counts, dtype=np.float64) for year, counts in history["annual_counts"].items()}
    if (not annual or history["classes"] != CLASSES or history["smoothing_per_class"] != 1 or
            history["windows"] != list(WINDOWS) or history["label_files_opened"] != ["y_train.npy"] or
            any(c.shape != (CLASSES,) or np.any(c < 0) or not np.equal(c, c.astype(np.int64)).all()
                for c in annual.values())):
        raise ValueError("Invalid training-history counts or prior protocol")
    overall = sum(annual.values())
    if overall.sum() != history["train_count"]:
        raise ValueError("Annual counts do not sum to the training split size")
    def probability(counts):
        return (counts + 1.) / (counts.sum() + CLASSES)
    last = max(annual)
    return {w: np.log(probability(sum(c for year, c in annual.items() if year > last - w)) /
                      probability(overall)) for w in WINDOWS}


def read_inputs(args):
    data = train.read_json(args.cache / "metadata.json")
    hist = train.read_json(args.history)
    source_sha = train.digest(Path(__file__))
    sp = data["splits"]["train"]
    if (hist["cache_metadata_sha256"] != train.digest(args.cache / "metadata.json") or
            hist["train_ids_sha256"] != sp["ids_sha256"] or hist["train_labels_sha256"] != sp["labels_sha256"]
            or hist["temporal_sha256"] != source_sha or hist["train_count"] != sp["count"]):
        raise ValueError("History and source dataset or temporal program diverged")
    cal_path = args.calibration / "validation.json"
    cal = train.read_json(cal_path)
    if (cal["calibration_sha256"] != train.digest(Path(calibration.__file__)) or
            cal["validation_ids_sha256"] != data["splits"]["valid"]["ids_sha256"] or
            cal["count"] != data["splits"]["valid"]["count"]):
        raise ValueError("Calibration logits use a different split or program")
    logits = train.open_array(args.calibration, "valid_logits.npy", cal["valid_logits_sha256"])
    if logits.shape != (cal["count"], CLASSES) or logits.dtype != np.float32:
        raise ValueError("Unexpected calibration logits shape/dtype")
    prior, weight, mix_sha = None, 0., None
    if args.mixture_lock is not None:
        mix = train.read_json(args.mixture_lock)
        mix_sha = train.digest(args.mixture_lock)
        matches = [e for e in mix["checkpoints"] if e["validation_sha256"] == train.digest(cal_path)]
        if (len(matches) != 1 or matches[0]["checkpoint_sha256"] != cal["files"]["best.pt"] or
                mix["weights"] != list(calibration.WEIGHTS) or
                mix["winner_weight"] != mix["weights"][int(np.argmax(mix["total_hits"]))]):
            raise ValueError("Calibration is not a member of the supplied mixture lock")
        weight = mix["winner_weight"]
        if weight:
            if args.prior is None:
                raise ValueError("A nonzero locked mixture requires --prior")
            if train.digest(args.prior.parent / "metadata.json") != cal["prior_metadata_sha256"]:
                raise ValueError("Prior metadata differs from the calibrated source")
            prior = train.open_array(args.prior.parent, args.prior.name, cal["prior_sha256"])
            if prior.shape != (data["num_nodes_by_type"]["paper"], CLASSES):
                raise ValueError("Unexpected prior shape")
    rec = dict(temporal_sha256=source_sha, history_sha256=train.digest(args.history), grid=GRID,
               model_settings=cal["model_settings"], feature_metadata_sha256=cal["feature_metadata_sha256"],
               calibration_validation_sha256=train.digest(cal_path), valid_logits_sha256=cal["valid_logits_sha256"],
               prior_sha256=cal["prior_sha256"] if weight else None, mixture_lock_sha256=mix_sha,
               mixture_weight=weight, checkpoint_sha256=cal["files"]["best.pt"], epoch=cal["epoch"],
               seed=cal["seed"], run=cal["run"], count=cal["count"])
    return data, cal, rec, logits, prior, log_ratios(hist)


def base_scores(logits, prior, weight):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite model logits")
    if not weight:
        return logits
    values = prior.astype(np.float32)
    mass = values.sum(axis=1, keepdims=True)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid graph prior")
    np.divide(values, mass, where=mass > 0, out=values)
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    mixed = (1 - weight) * prob + weight * values
    # float64 logarithm preserves distinctions among finite FP32 probabilities.
    with np.errstate(divide="ignore"):
        scores = np.log(mixed.astype(np.float64))
    empty = mass.ravel() == 0
    scores[empty] = logits[empty]
    return scores


def score_batches(batches, prior, weight, ratios, grid):
    hits = np.zeros(len(grid), dtype=np.int64)
    predictions = []
    for logits, ids, labels in batches:
        score = base_scores(logits, prior[ids] if weight else None, weight)
        for i, choice in enumerate(grid):
            adjusted = score if choice["eta"] == 0 else score + choice["eta"] * ratios[choice["years"]]
            pred = adjusted.argmax(axis=1)
            hits[i] += int(np.sum(pred == labels))
            if len(grid) == 1:
                predictions.append(pred.astype(np.int32))
    return hits.tolist(), np.concatenate(predictions) if predictions else None


def saved_batches(logits, split):
    rows, y = split
    for start in range(0, len(rows), 1024):
        sl = slice(start, min(len(rows), start + 1024))
        yield logits[sl], rows[sl].numpy(), y[sl].numpy()


def lock(args):
    records = [train.read_json(run / "validation.json") for run in args.runs]
    if len(records) != 3 or len({r["seed"] for r in records}) != 3:
        raise ValueError("Expected three distinct seeds for a common time-shift setting")
    shared = ("temporal_sha256", "history_sha256", "grid", "model_settings", "feature_metadata_sha256",
              "prior_sha256", "mixture_lock_sha256", "mixture_weight", "count")
    if records[0]["grid"] != GRID or any(r[k] != records[0][k] for r in records for k in shared):
        raise ValueError("Temporal validation configurations differ across seeds")
    total = np.asarray([r["hits"] for r in records], dtype=np.int64).sum(axis=0)
    entries = [dict(run=r["run"], seed=r["seed"], checkpoint_sha256=r["checkpoint_sha256"],
                    validation_sha256=train.digest(run / "validation.json")) for r, run in zip(records, args.runs)]
    result = dict(grid=GRID, total_hits=total.tolist(), total_count=sum(r["count"] for r in records),
                  winner=GRID[int(np.argmax(total))], checkpoints=entries,
                  criterion="Pooled validation hits; ties prefer smaller eta, then shorter window")
    new_json(args.out, result)
    print(json.dumps(result), flush=True)


@torch.no_grad()
def live_batches(net, tables, cfg, split):
    ids, labels = split
    batch = cfg["batch_size"]
    for start in range(0, len(ids), batch):
        sl = slice(start, min(start + batch, len(ids)))
        yield train.forward(net, tables, ids[sl], cfg).cpu().numpy(), ids[sl].cpu().numpy(), labels[sl].cpu().numpy()


def test(args, data, cal, rec, prior, ratios, manifest):
    if train.fingerprints(args.run) != cal["files"]:
        raise ValueError("Model artifacts differ from validation")
    identity = train.read_json(args.run / "inputs.json")
    module = train.model_module()
    checks = dict(cache_metadata_sha256=train.digest(args.cache / "metadata.json"),
                  feature_metadata_sha256=train.digest(args.features / "metadata.json"),
                  trainer_sha256=train.digest(Path(train.__file__)), model_sha256=train.digest(Path(module.__file__)),
                  encoder_sha256=train.digest(Path(inspect.getfile(module.MultiLayerParamNonHarmonicEncoding))))
    if any(identity[k] != v for k, v in checks.items()) or checks["feature_metadata_sha256"] != cal["feature_metadata_sha256"]:
        raise ValueError("Frozen model inputs or program differ")
    cfg = train.read_json(args.run / "config.json")
    data, feat = train.read_metadata(args)
    device = train.device_setup(args.device, cfg["seed"])
    tables = train.load_tables(args, cfg, data, feat, device)
    net = train.build(cfg, data, feat, device)
    ckpt = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    if ckpt["config"] != cfg or ckpt["epoch"] != rec["epoch"]:
        raise ValueError("Checkpoint epoch or configuration mismatch")
    net.load_state_dict(ckpt["state"], strict=True)
    net.eval()
    winner = manifest["winner"]
    val = train.load_split(args, "valid", data, device)
    raw = np.load(args.run / "valid_predictions.npy", allow_pickle=False)
    def verified():
        start = 0
        for logits, ids, y in live_batches(net, tables, cfg, val):
            if not np.array_equal(logits.argmax(axis=1), raw[start:start + len(y)]):
                raise ValueError("Frozen validation class predictions failed replay")
            start += len(y)
            yield logits, ids, y
    valid_hits, _ = score_batches(verified(), prior, rec["mixture_weight"], ratios, [winner])
    if valid_hits[0] != rec["hits"][GRID.index(winner)]:
        raise ValueError("Selected temporal validation score failed replay")
    split = train.load_split(args, "test", data, device)
    counts, preds = score_batches(live_batches(net, tables, cfg, split), prior, rec["mixture_weight"], ratios, [winner])
    path = args.out / "test_predictions.npy"
    train.save_predictions(path, torch.from_numpy(preds))
    result = dict(seed=cfg["seed"], epoch=rec["epoch"], winner=winner, mixture_weight=rec["mixture_weight"],
                  hits=counts[0], count=len(preds), accuracy=counts[0] / len(preds), validation_replay_hits=valid_hits[0],
                  checkpoint_sha256=rec["checkpoint_sha256"], predictions_sha256=train.digest(path),
                  lock_sha256=train.digest(args.lock), history_sha256=rec["history_sha256"])
    train.write_json(args.out / "test.json", result)
    print(json.dumps(result), flush=True)


def main(args):
    if args.action == "fit":
        return fit(args)
    if args.action == "lock":
        return lock(args)
    if args.action == "test":
        manifest = train.read_json(args.lock)
        checksum = train.digest(args.out / "validation.json")
        matches = [e for e in manifest["checkpoints"] if e["validation_sha256"] == checksum]
        if (len(matches) != 1 or manifest["grid"] != GRID
                or manifest["winner"] != GRID[int(np.argmax(manifest["total_hits"]))]):
            raise ValueError("Temporal selection lock differs from this validation run")
    data, cal, rec, logits, prior, ratios = read_inputs(args)
    split = train.load_split(args, "valid", data, torch.device("cpu"))
    hits, _ = score_batches(saved_batches(logits, split), prior, rec["mixture_weight"], ratios, GRID)
    if hits[0] != cal["hits"][cal["weights"].index(rec["mixture_weight"])]:
        raise ValueError("Unadjusted calibration validation score failed replay")
    rec["hits"] = hits
    if args.action == "valid":
        args.out.mkdir(parents=True, exist_ok=False)
        new_json(args.out / "validation.json", rec)
        print(json.dumps(dict(seed=rec["seed"], count=rec["count"], grid=GRID, hits=hits)), flush=True)
    else:
        if rec != train.read_json(args.out / "validation.json") or matches[0]["checkpoint_sha256"] != rec["checkpoint_sha256"]:
            raise ValueError("History, model, prior or validation grid differs from the lock")
        test(args, data, cal, rec, prior, ratios, manifest)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    fit_p = commands.add_parser("fit")
    for arg in ("cache", "zip", "out"):
        fit_p.add_argument("--" + arg, type=Path, required=True)
    lock_p = commands.add_parser("lock")
    lock_p.add_argument("--runs", nargs=3, required=True, type=Path)
    lock_p.add_argument("--out", required=True, type=Path)
    for action in ("valid", "test"):
        sub = commands.add_parser(action)
        for arg in ("cache", "calibration", "history", "out"):
            sub.add_argument("--" + arg, type=Path, required=True)
        sub.add_argument("--mixture-lock", type=Path)
        sub.add_argument("--prior", type=Path)
        if action == "test":
            for arg in ("run", "features", "lock"):
                sub.add_argument("--" + arg, type=Path, required=True)
            sub.add_argument("--device", default="npu:0")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
