"""Retune the shared band-residual architecture against a locked baseline."""
import argparse
import shlex
from pathlib import Path
from statistics import mean

import optuna

from scripts import tune_nofo_operators as search
from scripts.tune_nofo_operators_fixed_grok import baseline_config

joint = search.joint
DATASETS = ("cora", "pubmed", "actor")
ARM = "band_residual"
DEV = list(range(8101, 8104))
CONFIRM = list(range(8201, 8211))


def protocol(args, dataset):
    meta = search.protocol(args, dataset, ARM)
    previous = args.anchor / dataset / ARM / "frozen.json"
    frozen = joint.read(previous)
    if frozen["arm"] != ARM:
        raise ValueError(f"Unexpected previous architecture in {previous}")
    anchor = frozen["config"]
    space = meta["search_space"]
    candidates = [dict(anchor)]
    source = joint.ROOT / "scripts/run.sh"
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip().startswith(("python -m scripts.train ", "python -m scripts.train_AS ")):
            continue
        tokens = shlex.split(line, comments=True)[3:]
        options = dict(zip(tokens[::2], tokens[1::2]))
        if options.get("--dataset") != dataset:
            continue
        config = dict(anchor)
        for key in space:
            if f"--{key}" in options:
                config[key] = type(anchor[key])(options[f"--{key}"])
        if config not in candidates:
            candidates.append(config)
    extra = {
        "lr": [0.002, 0.0075, 0.015], "nlayer": [1, 2, 3, 4],
        "num_freq": [6, 12, 24], "num_layers": [3],
        "feat_dropout": [0.1, 0.2, 0.4], "prop_dropout": [0.1, 0.2, 0.4],
        "tran_dropout": [0.1, 0.2, 0.4], "weight_decay": [0.0001, 0.00025],
    }
    for key, values in space.items():
        space[key] = sorted(set(values + extra.get(key, []) + [row[key] for row in candidates]))
    meta.update(anchor_config=anchor, candidates=candidates, trials=args.trials, search_seed=81207,
                previous_sha256=joint.sha256(previous), run_sh_sha256=joint.sha256(source))
    meta["source_sha256"]["scripts/retune_nofo_band.py"] = joint.sha256(Path(__file__))
    return meta


def develop(folder, meta, inputs):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=meta["search_seed"]))
    space = meta["search_space"]
    for config in meta["candidates"]:
        study.enqueue_trial({key: config[key] for key in space})

    def objective(trial):
        config = dict(meta["anchor_config"], **{
            key: trial.suggest_categorical(key, values) for key, values in space.items()
        })
        path = folder / "trials" / f"{trial.number:03d}"
        records = [joint.fit_seed(path / str(seed), "dev", ARM, seed, config, inputs) for seed in DEV]
        scores = {key: mean(record[key] for record in records) for key in ("val_accuracy", "val_loss")}
        joint.immutable(path / "summary.json", dict(
            trial=trial.number, arm=ARM, config=config, dev_seeds=DEV, **scores
        ))
        return scores["val_accuracy"]

    study.optimize(objective, n_trials=meta["trials"])


def run(args):
    joint.DEV, joint.CONFIRM = DEV, CONFIRM
    search.trainer.model_for = search.build_model
    baseline = {dataset: baseline_config(args, dataset) for dataset in DATASETS}
    baseline_path = args.output / "fixed_grok_baseline.json"
    joint.immutable(baseline_path, baseline)
    hashes = {}
    for dataset in DATASETS:
        folder = args.output / dataset / ARM
        folder.mkdir(parents=True, exist_ok=True)
        meta = protocol(args, dataset)
        if len(meta["candidates"]) > args.trials:
            raise ValueError("Trial budget is smaller than the historical candidate count")
        joint.immutable(folder / "protocol.json", meta)
        if not (folder / "frozen.json").exists():
            develop(folder, meta, joint.load_inputs(dataset, args.device, args.archive, DEV))
        joint.freeze(folder, meta)
        hashes[dataset] = joint.sha256(folder / "frozen.json")
    joint.immutable(args.output / "global_freeze.json", dict(
        operator=ARM, config_sha256=hashes, baseline_sha256=joint.sha256(baseline_path)
    ))
    for dataset in DATASETS:
        root = args.output / dataset
        frozen = joint.read(root / ARM / "frozen.json")
        previous = joint.read(root / ARM / "protocol.json")["anchor_config"]
        inputs = joint.load_inputs(dataset, args.device, args.archive, CONFIRM)
        for seed in CONFIRM:
            joint.fit_seed(root / ARM / "confirm" / str(seed), "confirm", ARM, seed,
                           frozen["config"], inputs)
            joint.fit_seed(root / "grok_fixed" / "confirm" / str(seed), "confirm", "grok", seed,
                           baseline[dataset]["config"], inputs)
            joint.fit_seed(root / "band_previous" / "confirm" / str(seed), "confirm", ARM, seed,
                           previous, inputs)
        del inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "prior", "anchor", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with joint.writer_lock(args.output):
        run(args)


if __name__ == "__main__":
    main()
