"""Run one development unit, with separate fitting, checkpoint selection and scoring."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from large_graph_opt.train_full_band import run


def execute(a, make_partition, install_operator):
    roman = a.dataset == "roman-empire"
    seed = 42 + a.unit
    split = a.unit if roman and a.official else 0
    out = a.out / a.dataset / a.arm / str(a.unit)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"{a.dataset}-s{split}-seed{seed}.pt"
    stats = {}

    def partition(ids, labels):
        parts = tuple(np.ascontiguousarray(x, dtype="<i8") for x in make_partition(ids, labels))
        joined = np.concatenate(parts)
        if len(parts) != 3 or any(not len(p) for p in parts):
            raise ValueError("Expected three nonempty development partitions")
        if np.unique(joined).size != joined.size or not np.isin(joined, ids[0]).all():
            raise ValueError("Development partitions overlap or use nodes outside official training")
        for name, p in zip(("fit", "selection", "score"), parts):
            stats[name] = dict(count=len(p), sha256=hashlib.sha256(p.tobytes()).hexdigest())
        return parts

    config = SimpleNamespace(
        dataset=a.dataset, device=a.device, root=a.root, edges=a.edges,
        out=out, seed=seed - split, replay=None, archived_hidden=False, test=False,
        structure=True, standardize=True, hops=0, completion=0, independent=False,
        depth=3, width=128, heads=2, order=3, attention_dropout=.4,
        feature_dropout=.45 if roman else .3, propagation_dropout=0.,
        lr=.005, decay=.0005, plateau=0,
        epochs=a.epochs or ((2000 if roman else 1000) if a.official else (1200 if roman else 700)),
        patience=(300 if a.official else 200) if roman else 100,
    )
    if a.official:
        if a.replay:
            summary = json.loads((out / "official_validation.json").read_text())
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != summary["checkpoint_sha256"]:
                raise ValueError("Official checkpoint checksum changed")
            config.replay = checkpoint
            valid = run(config, split, build_operator=install_operator)
            expected = round(summary["training"]["valid"] * valid["total"])
            if abs(valid["correct"] - expected) > 5:
                raise ValueError(f"Official validation replay mismatch: {valid['correct']} vs {expected}")
            config.test = True
            test = run(config, split, build_operator=install_operator)
            with (out / "official_test.json").open("x") as stream:
                json.dump(dict(valid=valid, test=test, sha256=summary["checkpoint_sha256"]), stream, indent=2)
            return
        result = run(config, split, build_operator=install_operator)
        summary = dict(arm=a.arm, unit=a.unit, training=result,
                       checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        (out / "official_validation.json").write_text(json.dumps(summary, indent=2))
        return
    result = run(config, split, partition=partition, build_operator=install_operator)
    config.replay, config.test = checkpoint, True
    scored = run(config, 0, partition=partition, build_operator=install_operator)
    scored["partition"] = "development_score"
    summary = dict(arm=a.arm, unit=a.unit, partitions=stats, training=result, score=scored,
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (out / "development.json").write_text(json.dumps(summary, indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("roman-empire", "ogbn-arxiv"), required=True)
    p.add_argument("--unit", type=int, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--edges", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, help="Override for an isolated smoke run")
    p.add_argument("--official", action="store_true", help="Train and select on official masks")
    p.add_argument("--replay", action="store_true", help="Replay locked official checkpoints")
    return p


def main():
    from large_graph_opt.round2.splits import development_indices

    options = parser()
    a = options.parse_args()
    if a.replay:
        if not a.official:
            options.error("--replay requires --official")
        decision = json.loads((a.out / "official_decision.json").read_text())
        if decision["winner"] is None or a.arm not in ("baseline", decision["winner"]):
            options.error("Only the winning arm and paired baseline may be tested")
    install = None
    if a.arm != "baseline":
        from large_graph_opt.round2.operators import install_variant

        def install(model, source, nodes, device):
            install_variant(model, source, nodes, device, a.arm)
    execute(a, lambda ids, labels: development_indices(a.dataset, a.root, ids[0], labels, a.unit), install)


if __name__ == "__main__":
    main()
