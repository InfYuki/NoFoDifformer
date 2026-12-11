"""Retrain the configuration selected by official validation in an archived Round 4 experiment."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def command(experiment, dataset, unit, out, device):
    decision = json.loads((experiment / "combined-validation.json").read_text())[dataset]
    variant = decision["winner"] or "default"
    records = []
    for phase in ("official", "extra_official"):
        records += json.loads((experiment / f"{phase}.json").read_text())
    jobs = [j for j in records if (j["dataset"], j["variant"], j["unit"]) == (dataset, variant, unit)]
    if len(jobs) != 1:
        raise ValueError(f"Expected exactly one archived official training configuration for {dataset}/{unit}/{variant}")
    j = jobs[0]
    if "--official" not in j["args"] or any(x in j["args"] for x in ("--test", "--replay")):
        raise ValueError("Invalid official training configuration")
    edges = "roman_empire.npz" if dataset == "roman-empire" else "arxiv_edges.npz"
    return [sys.executable, "-Bu", "-m", j["module"], "--root", "data", "--edges", f"data/{edges}",
            "--dataset", dataset, "--unit", str(unit), "--seed", str(j["seed"]), "--arm", j["arm"],
            "--preset", j["preset"], "--device", device, "--out", str(out.resolve()), *j["args"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--dataset", choices=("roman-empire", "ogbn-arxiv"), required=True)
    p.add_argument("--unit", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args()
    path = args.experiment.resolve()
    cmd = command(path, args.dataset, args.unit, args.out, args.device)
    print(shlex.join(cmd), flush=True)
    if not args.print_only:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(path), str(path / "src"))),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(cmd, cwd=path, env=env, check=True)
