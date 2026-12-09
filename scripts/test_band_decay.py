"""Pair two optimizers of the same band-residual model with a locked GrokFormer."""
import argparse
from pathlib import Path

import torch

from ablations.protocol import DATASETS, ROOT, sha256
from scripts.tune_nofo_joint import fit_seed, immutable, load_inputs, read, writer_lock


SEEDS = list(range(9201, 9211))
ARMS = ("band_residual", "band_no_decay", "grok")
RETUNED = ("cora", "pubmed", "actor")


def protocol(args):
    files = (
        "scripts/test_band_decay.py", "scripts/tune_nofo_joint.py",
        "scripts/train_nofo_candidates.py", "models/model_DTGFKAN.py",
        "models/nofo_multiscale.py", "models/nofo_experimental.py",
        "ablations/protocol.py", "ablations/models.py",
    )
    sources = {name: sha256(ROOT / name) for name in files}
    sources["upstream/model.py"] = sha256(args.archive / "upstream/model.py")
    datasets = {}
    for dataset in DATASETS:
        source = args.retuned if dataset in RETUNED else args.operators
        nofo = source / dataset / "band_residual" / "frozen.json"
        grok = args.prior / dataset / "grok" / "frozen.json"
        n, g = read(nofo), read(grok)
        if n["arm"] != "band_residual" or g["arm"] != "grok":
            raise ValueError(f"Unexpected frozen arm for {dataset}")
        data_hash = sha256(ROOT / "data" / (dataset + ".pt"))
        for file, entry in ((nofo, n), (grok, g)):
            path = file.with_name("protocol.json")
            old = read(path)
            if (entry["protocol_sha256"] != sha256(path) or old["data_sha256"] != data_hash
                    or old["upstream_sha256"] != sources["upstream/model.py"]):
                raise ValueError(f"Archive identity mismatch in {file}")
        datasets[dataset] = dict(nofo=n["config"], grok=g["config"],
                                 nofo_frozen_sha256=sha256(nofo), grok_frozen_sha256=sha256(grok),
                                 data_sha256=data_hash)
    return dict(seeds=SEEDS, arms=list(ARMS), datasets=datasets, sources=sources,
                torch_version=str(torch.__version__), device=args.device,
                protocol="Frozen hyperparameters; historical class-quota split; first maximum validation accuracy; stop on validation loss.",
                primary="band_no_decay minus band_residual, paired by seed; six two-sided tests, Holm",
                secondary="band_no_decay minus frozen GrokFormer; separate six-test Holm family")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("archive", "grokformer_reproduction"), ("operators", "nofo_operators"),
                          ("retuned", "nofo_band_retune"), ("prior", "nofo_joint_optuna"),
                          ("output", "nofo_band_decay")):
        parser.add_argument("--" + name, type=Path, default=ROOT / "runs" / default)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with writer_lock(args.output):
        meta = protocol(args)
        immutable(args.output / "protocol.json", meta)
        for dataset in DATASETS:
            print(f"Dataset {dataset}", flush=True)
            inputs = load_inputs(dataset, args.device, args.archive, SEEDS)
            config = meta["datasets"][dataset]
            counts = {}
            for seed in SEEDS:
                indices, _ = inputs[2][seed]
                counts[str(seed)] = {name: torch.bincount(inputs[1][idx],
                                     minlength=int(inputs[1].max()) + 1).cpu().tolist()
                                     for name, idx in zip(("train", "valid", "test"), indices)}
            folder = args.output / dataset
            folder.mkdir(exist_ok=True)
            immutable(folder / "class_counts.json", counts)
            for seed in SEEDS:
                for arm in ARMS:
                    cfg = config["grok" if arm == "grok" else "nofo"]
                    fit_seed(folder / arm / str(seed), "confirm", arm, seed, cfg, inputs)
            del inputs


if __name__ == "__main__":
    main()
