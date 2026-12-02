"""Freeze the same random-search candidate budget for all seven variants."""

import argparse
import random

from ablations.protocol import resolve, validate_config, write_json


SPACE = {
    "nlayer": [1, 2, 3], "k": [1, 2, 3, 5], "num_layers": [1, 2, 3],
    "num_freq": [4, 8, 16, 32], "Omega": [50.0, 100.0], "delta_min": [0.05, 0.25, 0.5],
    "hidden_dim": [64, 128], "dim": [16, 32], "nheads": [1, 2], "lr": [0.005, 0.01],
    "weight_decay": [0.00005, 0.0005], "feat_dropout": [0.0, 0.3, 0.5, 0.7],
    "tran_dropout": [0.0, 0.3, 0.5, 0.7], "prop_dropout": [0.0, 0.3, 0.5, 0.7],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--matched-layers", type=int, default=2)
    args = parser.parse_args()
    if args.trials < 1 or args.matched_layers < 2:
        parser.error("trials > 0 and matched-layers >= 2 are required")
    path = resolve(args.output)
    if path.exists():
        raise FileExistsError(path)
    # Filter the complete legal finite space before drawing; no failed-trial replacements.
    depth_pairs = [(l, f) for l in SPACE["num_layers"] for f in SPACE["num_freq"]
                   if l * f % args.matched_layers == 0]
    if not depth_pairs:
        parser.error("No depth/frequency pair supports this matched-layers value")
    rng = random.Random(args.seed)
    candidates = []
    for _ in range(args.trials):
        candidate = {name: rng.choice(values) for name, values in SPACE.items()}
        candidate["num_layers"], candidate["num_freq"] = rng.choice(depth_pairs)
        candidates.append(validate_config(candidate))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, candidates)
    write_json(path.with_suffix(".manifest.json"), {"seed": args.seed, "trials": args.trials,
        "space": SPACE, "matched_layers": args.matched_layers,
        "depth_pairs": depth_pairs, "sampling": "with replacement; list frozen before test evaluation"})


if __name__ == "__main__":
    main()
