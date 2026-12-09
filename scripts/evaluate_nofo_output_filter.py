"""Select a frozen logit filter on development splits, then replay paired confirmation."""
import argparse
import math
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from ablations.protocol import DATASETS, ROOT, sha256
from models.nofo_output_filter import MIN_ROW_MASS, SpectralLogitFilter, filter_logits, spectral_logit_residual
from scripts.probe_nofo_band_checkpoints import ARM, RETUNED, load_archive
from scripts.report_nofo_optimization import holm, paired_stats
from scripts.train_nofo_candidates import model_for, read
from scripts.tune_nofo_joint import immutable, load_inputs, writer_lock


GRID = (0., -0.5, -0.25, 0.125, 0.25, 0.5)
CONFIRM = list(range(9201, 9211))


def selection_rule():
    return dict(grid=list(GRID), min_row_mass=MIN_ROW_MASS, confirm_seeds=CONFIRM,
                selection=["max mean validation accuracy", "min mean validation CE",
                           "min absolute strength", "grid order"],
                sources={name: sha256(ROOT / name) for name in (
                    "models/nofo_output_filter.py", "scripts/evaluate_nofo_output_filter.py")})


def scores(logits, labels):
    return dict(accuracy=(logits.argmax(-1) == labels).sum().item() / len(labels),
                ce=F.cross_entropy(logits, labels).item())


def replay(path, arm, config, seed, inputs, confirmation):
    graph, labels, splits, grok = inputs
    indices, hashes = splits[seed]
    row = read(path / "result.json")
    if (row["arm"] != arm or row["seed"] != seed or row["config"] != config
            or ("test_accuracy" in row) != confirmation or row["lr_scale"] != 1.0):
        raise ValueError("Unexpected checkpoint metadata in %s" % path)
    matching_split = (row["split_hashes"] == hashes if confirmation
                      else row["split_hashes"][1] == hashes[1])
    if not matching_split:
        raise ValueError("Split hash mismatch in %s" % path)
    model = model_for(arm, config, int(labels.max()) + 1, graph[2].size(1), labels.device, grok)
    checkpoint = path / "best.pt"
    model.load_state_dict(load_archive(checkpoint), strict=True)
    model.eval()
    logits = model(*graph)
    checked = {}
    for name, index in ([("val", 1), ("test", 2)] if confirmation else [("val", 1)]):
        idx = indices[index]
        score = scores(logits[idx], labels[idx])
        if not math.isclose(score["accuracy"], row[name + "_accuracy"], abs_tol=1e-7, rel_tol=0):
            raise ValueError("%s accuracy replay mismatch in %s: %.9f vs %.9f" %
                             (name, path, score["accuracy"], row[name + "_accuracy"]))
        checked[name] = score
    return logits, checked, sha256(checkpoint)


@torch.no_grad()
def develop(args):
    datasets = {}
    archive_hash = sha256(args.archive / "upstream/model.py")
    for ds in DATASETS:
        source = args.retuned if ds in RETUNED else args.operators
        folder = source / ds / ARM
        freeze_path = folder / "frozen.json"
        winner = read(freeze_path)
        protocol_path = folder / "protocol.json"
        protocol = read(protocol_path)
        trial = folder / "trials" / ("%03d" % winner["trial"])
        summary = read(trial / "summary.json")
        seeds = list(range(8101, 8104) if ds in RETUNED else range(7101, 7104))
        data_hash = sha256(ROOT / "data" / (ds + ".pt"))
        if (winner["arm"] != ARM or winner["dev_seeds"] != seeds
                or protocol["dataset"] != ds or protocol["family"] != ARM
                or protocol["data_sha256"] != data_hash or protocol["upstream_sha256"] != archive_hash
                or winner["protocol_sha256"] != sha256(protocol_path)
                or any(summary[k] != winner[k] for k in ("trial", "dev_seeds", "arm", "config"))):
            raise ValueError("Development archive mismatch in %s" % folder)
        inputs = load_inputs(ds, args.device, args.archive, seeds)
        graph, labels, splits, _ = inputs
        runs = []
        for seed in seeds:
            logits, _, checkpoint_hash = replay(trial / str(seed), ARM, winner["config"], seed, inputs, False)
            valid = splits[seed][0][1]
            residual = spectral_logit_residual(graph[0], graph[1], logits)[valid]
            grid_scores = [scores(filter_logits(logits[valid], residual, t), labels[valid]) for t in GRID]
            runs.append(dict(seed=seed, checkpoint_sha256=checkpoint_hash, validation_sha256=splits[seed][1][1],
                             grid_scores=grid_scores))
        candidates = [dict(t=t, accuracy=mean(r["grid_scores"][i]["accuracy"] for r in runs),
                           ce=mean(r["grid_scores"][i]["ce"] for r in runs)) for i, t in enumerate(GRID)]
        best = min(candidates, key=lambda r: (-r["accuracy"], r["ce"], abs(r["t"])))
        datasets[ds] = dict(t=best["t"], candidates=candidates, dev_runs=runs,
                            trial=winner["trial"], nofo_frozen_sha256=sha256(freeze_path),
                            data_sha256=data_hash)
        print("%s: validation selected t=%g" % (ds, best["t"]), flush=True)
        del inputs, graph, labels, splits, logits, residual
    immutable(args.output / "frozen.json", dict(rule=selection_rule(), archive_sha256=archive_hash,
                                               datasets=datasets))


@torch.no_grad()
def confirm(args):
    freeze_path = args.output / "frozen.json"
    frozen = read(freeze_path)
    protocol_path = args.decay / "protocol.json"
    protocol = read(protocol_path)
    if (frozen["rule"] != selection_rule() or set(frozen["datasets"]) != set(DATASETS)
            or protocol["seeds"] != CONFIRM or protocol["sources"]["upstream/model.py"] != frozen["archive_sha256"]
            or sha256(args.archive / "upstream/model.py") != frozen["archive_sha256"]):
        raise ValueError("Frozen output filter or confirmation protocol mismatch")
    datasets = {}
    for ds in DATASETS:
        selection = frozen["datasets"][ds]
        config = protocol["datasets"][ds]
        t = selection["t"]
        if (t not in GRID or config["nofo_frozen_sha256"] != selection["nofo_frozen_sha256"]
                or config["data_sha256"] != selection["data_sha256"]
                or sha256(ROOT / "data" / (ds + ".pt")) != selection["data_sha256"]):
            raise ValueError("Confirmation data/configuration changed for %s" % ds)
        inputs = load_inputs(ds, args.device, args.archive, CONFIRM)
        graph, labels, splits, _ = inputs
        head = SpectralLogitFilter(t).eval()
        runs = []
        for seed in CONFIRM:
            path = args.decay / ds
            logits, band, band_hash = replay(path / ARM / str(seed), ARM, config["nofo"], seed, inputs, True)
            _, grok, grok_hash = replay(path / "grok" / str(seed), "grok", config["grok"], seed, inputs, True)
            test = splits[seed][0][2]
            prediction = head(graph[0], graph[1], logits)
            runs.append(dict(seed=seed, split_hashes=splits[seed][1], test_nodes=len(test),
                             band_sha256=band_hash, grok_sha256=grok_hash,
                             band_residual=band["test"], grok=grok["test"],
                             filtered=scores(prediction[test], labels[test])))
        datasets[ds] = dict(t=t, runs=runs)
        print("%s: paired confirmation complete" % ds, flush=True)
        del inputs, graph, labels, splits, logits, prediction
    comparisons = {}
    for reference in (ARM, "grok"):
        stats = {ds: paired_stats([100 * (row["filtered"]["accuracy"] - row[reference]["accuracy"])
                                   for row in ds_data["runs"]]) for ds, ds_data in datasets.items()}
        adjusted = holm({ds: values[3] for ds, values in stats.items()})
        comparisons[reference] = {ds: dict(mean_delta_pp=d, ci95_pp=[lo, hi], p=p, p_holm=adjusted[ds])
                                  for ds, (d, lo, hi, p) in stats.items()}
    immutable(args.output / "confirmation.json", dict(frozen_sha256=sha256(freeze_path),
              decay_protocol_sha256=sha256(protocol_path), datasets=datasets, comparisons=comparisons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "confirm"), required=True)
    for flag, folder in (("operators", "nofo_operators"), ("retuned", "nofo_band_retune"),
                         ("archive", "grokformer_reproduction"), ("decay", "nofo_band_decay"),
                         ("output", "nofo_output_filter")):
        parser.add_argument("--" + flag, type=Path, default=ROOT / "runs" / folder)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with writer_lock(args.output):
        if args.stage == "dev":
            develop(args)
        else:
            confirm(args)


if __name__ == "__main__":
    main()
