"""Continue the six-graph NoFo search against previously locked GrokFormer."""
import argparse
from pathlib import Path

from scripts import tune_nofo_operators as search

joint = search.joint


def baseline_config(args, dataset):
    folder = args.prior / dataset / "grok"
    frozen_path = folder / "frozen.json"
    protocol_path = folder / "protocol.json"
    frozen = joint.read(frozen_path)
    protocol = joint.read(protocol_path)
    protocol_hash = joint.sha256(protocol_path)
    if (frozen["arm"] != "grok" or protocol["dataset"] != dataset
            or protocol["family"] != "grok" or frozen["protocol_sha256"] != protocol_hash):
        raise ValueError(f"Invalid prior GrokFormer configuration: {folder}")
    if (protocol["upstream_sha256"] != joint.sha256(args.archive / "upstream/model.py")
            or protocol["data_sha256"] != joint.sha256(joint.ROOT / "data" / f"{dataset}.pt")):
        raise ValueError(f"Prior GrokFormer model or data changed: {folder}")
    return dict(config=frozen["config"], trial=frozen["trial"],
                frozen_sha256=joint.sha256(frozen_path), protocol_sha256=protocol_hash)


def run(args):
    manifest = args.output / "fixed_grok_global_freeze.json"
    if (args.output / "global_freeze.json").exists() or (
        not manifest.exists() and any(args.output.glob("*/*/confirm/*/result.json"))
    ):
        raise ValueError("Earlier confirmation exists in this output directory")
    joint.FAMILIES, joint.DEV, joint.CONFIRM = search.OPERATORS, search.DEV, search.CONFIRM
    search.trainer.model_for = search.build_model
    baseline = {dataset: baseline_config(args, dataset) for dataset in joint.DATASETS}
    baseline_record = dict(
        datasets=baseline, prior_directory=str(args.prior.resolve()),
        confirm_seeds=search.CONFIRM,
        runner_sha256=joint.sha256(Path(__file__)),
    )
    lock = args.output / "fixed_grok_baseline.json"
    joint.immutable(lock, baseline_record)
    for dataset in joint.DATASETS:
        inputs = joint.load_inputs(dataset, args.device, args.archive, search.DEV)
        for arm in search.OPERATORS:
            folder = args.output / dataset / arm
            folder.mkdir(parents=True, exist_ok=True)
            meta = search.protocol(args, dataset, arm)
            with joint.writer_lock(folder):
                joint.immutable(folder / "protocol.json", meta)
                if not (folder / "frozen.json").exists():
                    joint.develop(folder, meta, inputs)
                joint.freeze(folder, meta)
        del inputs

    selection = search.choose_operator(args.output)
    selection["fixed_grok_baseline_sha256"] = joint.sha256(lock)
    joint.immutable(manifest, selection)
    for dataset in joint.DATASETS:
        inputs = joint.load_inputs(dataset, args.device, args.archive, search.CONFIRM)
        arm = selection["operator"]
        nofo = args.output / dataset / arm
        grok = args.output / dataset / "grok_fixed"
        frozen = joint.read(nofo / "frozen.json")
        if frozen["arm"] != arm:
            raise ValueError(f"Frozen operator changed: {nofo}")
        for seed in search.CONFIRM:
            joint.fit_seed(nofo / "confirm" / str(seed), "confirm", arm, seed,
                           frozen["config"], inputs)
            joint.fit_seed(grok / "confirm" / str(seed), "confirm", "grok", seed,
                           baseline[dataset]["config"], inputs)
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
