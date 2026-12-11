"""Run the independent frozen-weight diffusion protocol and summarize paired counts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from large_graph_opt.round4.diffuse import FORMULA, GRID, PROTOCOL, check, digest, read


DEV = {"roman-empire": 3, "ogbn-arxiv": 2}
OFFICIAL = {"roman-empire": 10, "ogbn-arxiv": 3}


def save(path, value, *, mutable=False):
    if path.is_file() and read(path) == value:
        return
    if path.exists() and not mutable:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".partial")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def weight(root, ds, unit, seed, official):
    phases = ("official", "extra_official") if official else (("regular",) if seed == 42 else ("confirm",))
    for phase in phases:
        p = root / "results" / phase / f"{ds}-default-u{unit}-s{seed}" / "checkpoint.pt"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing default weight for {ds} unit {unit} seed {seed} in {phases}")


def batch(root, ds, split, workers, config=None, lock=None):
    official = split in ("official", "test")
    dir_ = root / "independent" / ds
    configuration = read(config) if config else None
    def run_unit(unit):
        seed = (42+unit if official else 242 if split == "confirm" else 42)
        ck = weight(root, ds, unit, seed, official)
        output = dir_ / split / f"u{unit}-s{seed}.json"
        if not output.exists():
            command = [sys.executable, "-B", "-m", "large_graph_opt.round4.diffuse",
                       "--root", str(root / "data"), "--checkpoint", str(ck), "--out", str(output)]
            if config:
                command.extend(("--freeze-config", str(config)))
            if official:
                command.append("--official")
            if lock:
                command.extend(("--test", "--lock", str(lock)))
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            subprocess.run(command, env=env, check=True)
        row = read(output)
        phase = "test" if split == "test" else "official_validation" if official else "development"
        check((row["dataset"], row["unit"], row["seed"], row["phase"], row["protocol"], row["config"]) ==
              (ds, unit, seed, phase, PROTOCOL, configuration), f"Unexpected completed run in {output}")
        check(row["checkpoint_sha256"] == digest(ck), f"Checkpoint has changed since {output}")
        if lock:
            check(row["lock_sha256"] == digest(lock), f"Replay result belongs to a different lock: {output}")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_unit, range((OFFICIAL if official else DEV)[ds])))


def paired(rows, k, alpha, *, test=False):
    pairs = []
    for row in rows:
        entry = row["test"] if test else row
        options = [r for r in entry["candidates"] if (r["k"], r["alpha"]) == (k, alpha)]
        check(len(options) == 1, "Expected one score for this frozen configuration")
        a, b = options[0], entry["baseline"]
        total = b["total"]
        check(a["total"] == total and 0 <= min(a["correct"],b["correct"]) <= max(a["correct"],b["correct"]) <= total
              and total > 0, "Invalid paired counts")
        pairs.append(dict(unit=row["unit"], seed=row["seed"], total=total, correct=a["correct"],
                          reference_correct=b["correct"], delta_pp=100*(a["correct"]-b["correct"])/total,
                          candidate_ce=a["ce"], reference_ce=b["ce"],
                          source_correct=None if test else row["source"]["correct"],
                          cpu_source_delta_correct=None if test else row["cpu_source_delta_correct"]))
    differences = [p["delta_pp"] for p in pairs]
    scores = [100*p["correct"]/p["total"] for p in pairs]
    refs = [100*p["reference_correct"]/p["total"] for p in pairs]
    return dict(k=k, alpha=alpha, mean_pp=mean(differences), paired_sd_pp=stdev(differences),
                positive=sum(d > 0 for d in differences), n=len(pairs), worst_pp=min(differences),
                candidate_accuracy_pct=mean(scores), reference_accuracy_pct=mean(refs),
                candidate_sd_pct=stdev(scores), reference_sd_pct=stdev(refs), pairs=pairs)


def develop(root, ds, workers):
    rows = batch(root, ds, "screen", workers)
    scores = [paired(rows, k, alpha) for k, alpha in GRID]
    best = min(scores, key=lambda s: (-s["mean_pp"], s["k"], abs(s["alpha"]), s["alpha"]))
    result = dict(screen=scores, selected=None, confirm=None, dev_passed=False)
    if best["mean_pp"] > 0:
        cfg = dict(dataset=ds, k=best["k"], alpha=best["alpha"])
        path = root / "independent" / ds / "config.json"
        save(path, cfg)
        confirmed = batch(root, ds, "confirm", workers, config=path)
        check(all(a["partitions"] == b["partitions"] and a["edges_sha256"] == b["edges_sha256"] and
                  a["graph_sha256"] == b["graph_sha256"] for a, b in zip(rows, confirmed)),
              f"Unpaired development data for {ds}")
        metric = paired(confirmed, cfg["k"], cfg["alpha"])
        combined = mean((best["mean_pp"], metric["mean_pp"]))
        result.update(selected=cfg, confirm=metric, combined_mean_pp=combined,
                      dev_passed=metric["mean_pp"] > 0 and combined >= .20)
    return result


def official(root, ds, result, workers):
    if not result["dev_passed"]:
        result["official_passed"] = False
        return
    folder = root / "independent" / ds
    cfg_path = folder / "config.json"
    cfg = result["selected"]
    check(read(cfg_path) == cfg, "Development config mismatch")
    rows = batch(root, ds, "official", workers, config=cfg_path)
    metric = paired(rows, cfg["k"], cfg["alpha"])
    passed = metric["mean_pp"] >= .20 and metric["positive"] >= (7 if ds == "roman-empire" else 2)
    result.update(official=metric, official_passed=passed)
    if not passed:
        return
    entries = []
    for row, p in zip(rows, metric["pairs"]):
        unit, seed = p["unit"], p["seed"]
        file = f"official/u{unit}-s{seed}.json"
        entries.append(dict(unit=unit, seed=seed, checkpoint_sha256=row["checkpoint_sha256"],
                            validation_file=file, validation_sha256=digest(folder / file),
                            test_file=f"test/u{unit}-s{seed}.json", partitions=row["partitions"],
                            reference_correct=p["reference_correct"], correct=p["correct"], total=p["total"]))
    lock = dict(protocol=PROTOCOL, formula=FORMULA, config=cfg, config_sha256=digest(cfg_path),
                passed=True, checkpoints=entries)
    save(folder / "lock.json", lock)
    result["lock_sha256"] = digest(folder / "lock.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "official", "replay"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.root.resolve()
    path = root / "independent" / "summary.json"
    summary = read(path) if path.is_file() else dict(protocol=PROTOCOL, formula=FORMULA, datasets={})
    check(summary["protocol"] == PROTOCOL, "Incompatible independent summary")
    for ds in DEV:
        if args.phase == "dev":
            result = develop(root, ds, args.workers)
            existing = summary["datasets"].setdefault(ds, {})
            check(all(k not in existing or existing[k] == v for k,v in result.items()), "Prior development summary differs")
            existing.update(result)
        else:
            result = summary["datasets"][ds]
            folder = root / "independent" / ds
            if args.phase == "official":
                official(root, ds, result, args.workers)
            elif result["official_passed"]:
                lock = folder / "lock.json"
                check(result["lock_sha256"] == digest(lock), "Unexpected readout lock")
                cfg = result["selected"]
                rows = batch(root, ds, "test", args.workers, config=folder/"config.json", lock=lock)
                result["test"] = paired(rows, cfg["k"], cfg["alpha"], test=True)
        save(path, summary, mutable=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
