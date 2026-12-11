"""Verify the diagnostic reruns against their original split and score records."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    root = parser.parse_args().archive
    jobs = read(root / "spectral-trace.json")
    if len(jobs) != 40:
        raise ValueError("The spectral trace must cover all 40 paired training units")
    runs = []
    for job in jobs:
        dataset, arm, preset, unit, seed = (job[k] for k in ("dataset", "arm", "preset", "unit", "seed"))
        name = f"{dataset}-{arm}-{preset}-u{unit}-s{seed}"
        original = root / "results" / ("s" if seed == 42 else "s-cross") / name
        replay = root / "results" / "spectral-trace" / name
        before = read(original / "development.json")
        after = read(replay / "development.json")
        if before["partitions"] != after["partitions"]:
            raise ValueError(f"Partitions changed: {name}")
        train = read(replay / "training.json")
        diag = train["spectral_trace"]
        gated = read(replay / "gated_spectral_snapshot.json")
        for point in ("initial", "best"):
            if not diag[point]:
                raise ValueError(f"Missing {point} spectral snapshot: {name}")
            if len(gated[point]["layers"]) != 3 or any(
                "gated_shared_projection_l2" not in layer for layer in gated[point]["layers"]
            ):
                raise ValueError(f"Missing {point} gated norms: {name}")
        if len(train["trace"]) != train["epochs"]:
            raise ValueError(f"Training trace length mismatch: {name}")
        updates = [entry["update_l2"] for epoch in train["trace"]
                   for entry in epoch["frequency"].values()]
        if arm in {"baseline", "s3"} and not updates:
            raise ValueError(f"Missing measured frequency updates: {name}")
        if arm in {"s0", "s1", "s2"} and updates:
            raise ValueError(f"Unexpected frequency update: {name}")
        hits_before, hits_after = (row["score"]["correct"] for row in (before, after))
        representative = train["trace"] if unit == 0 and seed == 42 and arm in {"baseline", "s3"} else []
        runs.append(dict(job, hits_before=hits_before, hits_after=hits_after,
                         total=after["score"]["total"], update_measurements=len(updates),
                         max_update=max(updates, default=0), spectral=diag, gated=gated,
                         representative_trace=representative))
    result = dict(runs=runs, exact_score_matches=sum(row["hits_before"] == row["hits_after"] for row in runs))
    (root / "spectral_trace_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(runs=len(runs), exact_score_matches=result["exact_score_matches"])))


if __name__ == "__main__":
    main()
