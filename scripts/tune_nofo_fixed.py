"""Tune one NoFo operator and training recipe across six graphs."""
import argparse
from pathlib import Path

import optuna

from scripts import tune_nofo_joint as joint

NOFO = "freq_no_decay"
FAMILIES = (NOFO, "grok")
DEV = list(range(6101, 6104))
CONFIRM = list(range(6201, 6211))
TRIALS = 24


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    joint.FAMILIES, joint.DEV, joint.CONFIRM, joint.TRIALS = FAMILIES, DEV, CONFIRM, TRIALS
    for dataset in joint.DATASETS:
        inputs = joint.load_inputs(dataset, args.device, args.archive, DEV)
        for family in FAMILIES:
            args.dataset, args.family = dataset, family
            folder = args.output / dataset / family
            folder.mkdir(parents=True, exist_ok=True)
            meta = joint.protocol(args, args.archive)
            meta["source_sha256"]["scripts/tune_nofo_fixed.py"] = joint.sha256(Path(__file__))
            prior_group = "modified" if family == NOFO else "grok"
            prior = joint.read(args.prior / dataset / prior_group / "frozen.json")
            if family == NOFO and prior["arm"] != NOFO:
                prior = joint.read(args.prior / dataset / "original" / "frozen.json")
            space = meta["search_space"]
            anchor = meta["anchor_config"]
            warm = {key: prior["config"][key] for key in space}
            for key in space:
                space[key] = sorted(set(space[key] + [warm[key]]))
            meta["prior_candidate"] = warm
            with joint.writer_lock(folder):
                joint.immutable(folder / "protocol.json", meta)
                if not (folder / "frozen.json").exists():
                    study = optuna.create_study(
                        direction="maximize", sampler=optuna.samplers.TPESampler(seed=41207)
                    )
                    study.enqueue_trial({key: anchor[key] for key in space})
                    if warm != {key: anchor[key] for key in space}:
                        study.enqueue_trial(warm)

                    def objective(trial):
                        config = dict(anchor, **{
                            key: trial.suggest_categorical(key, values) for key, values in space.items()
                        })
                        path = folder / "trials" / ("%03d" % trial.number)
                        rows = [
                            joint.fit_seed(path / str(seed), "dev", family, seed, config, inputs)
                            for seed in DEV
                        ]
                        summary = dict(trial=trial.number, arm=family, config=config, dev_seeds=DEV)
                        for metric in ("val_accuracy", "val_loss"):
                            summary[metric] = sum(row[metric] for row in rows) / len(rows)
                        joint.immutable(path / "summary.json", summary)
                        return summary["val_accuracy"]

                    study.optimize(objective, n_trials=TRIALS)
                    joint.freeze(folder, meta)
        del inputs

    locked_hashes = joint.verify_global_freeze(args.output)
    joint.immutable(args.output / "global_freeze.json", locked_hashes)
    for dataset in joint.DATASETS:
        inputs = joint.load_inputs(dataset, args.device, args.archive, CONFIRM)
        for family in FAMILIES:
            folder = args.output / dataset / family
            with joint.writer_lock(folder):
                locked = joint.read(folder / "frozen.json")
                if locked["arm"] != family:
                    raise ValueError("Frozen operator changed")
                for seed in CONFIRM:
                    joint.fit_seed(folder / "confirm" / str(seed), "confirm", family, seed,
                                   locked["config"], inputs)
        del inputs


if __name__ == "__main__":
    main()
