"""Select one NoFo architecture using all six development datasets."""

import argparse
from pathlib import Path

from models import nofo_headwise, nofo_latent, nofo_multiscale
from scripts import train_nofo_candidates as trainer
from scripts import tune_nofo_joint as joint

OPERATORS = ("freq_no_decay", "latent", "headwise", "band_residual")
FAMILIES = (*OPERATORS, "grok")
DEV = list(range(7101, 7104))
CONFIRM = list(range(7201, 7211))
ORIGINAL_FACTORY = trainer.model_for


def build_model(arm, config, nclass, nfeat, device, grok):
    if arm == "latent":
        kwargs = {key: value for key, value in config.items() if key != "latent_width"}
        return nofo_latent.build_candidate(
            f"latent{config['latent_width']}", kwargs, nclass, nfeat, device
        )
    if arm == "headwise":
        return nofo_headwise.build_candidate(arm, config, nclass, nfeat, device)
    if arm == "band_residual":
        return nofo_multiscale.build_candidate(arm, config, nclass, nfeat, device)
    return ORIGINAL_FACTORY(arm, config, nclass, nfeat, device, grok)


def protocol(args, dataset, family):
    meta = joint.protocol(argparse.Namespace(dataset=dataset, family=family), args.archive)
    prior_group = "grok" if family == "grok" else "original"
    prior_path = args.prior / dataset / prior_group / "frozen.json"
    prior = joint.read(prior_path)["config"]
    meta["prior_sha256"] = joint.sha256(prior_path)
    space = meta["search_space"]
    for key in space:
        space[key] = sorted(set(space[key] + [prior[key]]))
    meta["anchor_config"].update({key: prior[key] for key in space})
    if family != "grok":
        meta["anchor_config"]["norm"] = "none"
    if family == "latent":
        space["latent_width"] = [32, 64]
        meta["anchor_config"]["latent_width"] = 32
    meta["trials"] = 24 if family == "grok" else 6
    for name in (
        "scripts/tune_nofo_operators.py", "models/nofo_accuracy.py", "models/nofo_latent.py",
        "models/nofo_headwise.py", "models/nofo_multiscale.py",
    ):
        meta["source_sha256"][name] = joint.sha256(joint.ROOT / name)
    return meta


def choose_operator(root):
    """Count pairwise validation wins per graph, crediting ties by halves."""
    scores = {}
    points = dict.fromkeys(OPERATORS, 0)
    for dataset in joint.DATASETS:
        scores[dataset] = {
            arm: joint.read(root / dataset / arm / "frozen.json")["val_accuracy"]
            for arm in OPERATORS
        }
        for arm, score in scores[dataset].items():
            points[arm] += sum(
                2 if score > other else int(score == other)
                for competitor, other in scores[dataset].items() if competitor != arm
            )
    # Equal aggregate ranks retain the earlier architecture in the declared order.
    return dict(operator=max(OPERATORS, key=points.get), pairwise_rank_points=points,
                validation_accuracies=scores, declared_order=list(OPERATORS),
                frozen_config_sha256=joint.verify_global_freeze(root))


def run(args):
    joint.FAMILIES, joint.DEV, joint.CONFIRM = FAMILIES, DEV, CONFIRM
    trainer.model_for = build_model
    for dataset in joint.DATASETS:
        inputs = joint.load_inputs(dataset, args.device, args.archive, DEV)
        for family in FAMILIES:
            folder = args.output / dataset / family
            folder.mkdir(parents=True, exist_ok=True)
            meta = protocol(args, dataset, family)
            with joint.writer_lock(folder):
                joint.immutable(folder / "protocol.json", meta)
                if not (folder / "frozen.json").exists():
                    joint.develop(folder, meta, inputs)
                joint.freeze(folder, meta)
        del inputs

    selection = choose_operator(args.output)
    joint.immutable(args.output / "global_freeze.json", selection)
    for dataset in joint.DATASETS:
        inputs = joint.load_inputs(dataset, args.device, args.archive, CONFIRM)
        for family in (selection["operator"], "grok"):
            folder = args.output / dataset / family
            locked = joint.read(folder / "frozen.json")
            if locked["arm"] != family:
                raise ValueError(f"Frozen operator changed in {folder}")
            for seed in CONFIRM:
                joint.fit_seed(folder / "confirm" / str(seed), "confirm", family, seed,
                               locked["config"], inputs)
        del inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with joint.writer_lock(args.output):
        run(args)


if __name__ == "__main__":
    main()
