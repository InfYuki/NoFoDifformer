"""Compare complementary candidates without using official test outcomes for selection."""

import argparse
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
import json
import hashlib

from large_graph_opt.round4 import study


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jobs_in(phase):
    return read(phase + ".json")


@lru_cache(None)
def original(dataset, variant, unit):
    for phase in ("regular", "screen", "mixed"):
        for job in jobs_in(phase):
            if (job["dataset"], job.get("variant", job["preset"] if phase == "regular" else "mixed"),
                job["unit"]) == (dataset, variant, unit):
                return phase, job
    raise KeyError((dataset, variant, unit))


def report(phase_job, official=False):
    phase, job = phase_job
    path = Path("results", phase, job["name"], "official_validation.json" if official else "development.json")
    data = read(path)
    if any(data[k] != job[k] for k in ("dataset", "arm", "unit", "seed")):
        raise ValueError(f"Job mismatch at {path}")
    return data


def pair(left, right, official=False):
    pairs = []
    if len(left) != len(right) or not left:
        raise ValueError("Incomplete pairing")
    for x, y in zip(left, right):
        a, b = report(x, official), report(y, official)
        if any(a[k] != b[k] for k in ("dataset", "unit", "seed", "partitions", "edges_sha256")):
            raise ValueError("Inconsistent dataset, seed or partition in pair")
        if a["score"]["total"] != b["score"]["total"]:
            raise ValueError("Inconsistent denominator")
        row = dict(unit=a["unit"], seed=a["seed"], candidate=a["score"]["correct"],
                   reference=b["score"]["correct"], total=a["score"]["total"],
                   seconds=a["training"]["seconds"], reference_seconds=b["training"]["seconds"])
        row["delta_pp"] = 100 * (row["candidate"] - row["reference"]) / row["total"]
        pairs.append(row)
    values = [x["delta_pp"] for x in pairs]
    return dict(mean_pp=mean(values), sd_pp=stdev(values) if len(values) > 1 else 0.,
                improved=sum(x > 0 for x in values), pairs=pairs,
                time_ratio=sum(x["seconds"] for x in pairs) / sum(x["reference_seconds"] for x in pairs))


def eligible(metrics):
    return metrics["mean_pp"] > 0 and (metrics["time_ratio"] <= 2 or metrics["mean_pp"] >= .20)


def ordered(metrics):
    return sorted(metrics, key=lambda v: (-metrics[v]["mean_pp"], metrics[v]["time_ratio"], v))


def simple_spec(dataset, variant):
    options = {"depth2": ["--graph-depth", "2"], "depth4": ["--graph-depth", "4"],
               "hidden192": ["--hidden-dim", "192"], "silu": ["--ffn-activation", "silu"]}
    if variant in options:
        return "default", options[variant]
    return "default", ["--extra-features", f"data/extra/{dataset}-{variant}.npy"]


def job(ds, variant, unit, seed, preset, flags, official=False):
    return dict(dataset=ds, unit=unit, seed=seed, arm="baseline" if ds == study.ROMAN else "quadratic",
                name=f"{ds}-{variant}-u{unit}-s{seed}", variant=variant, preset=preset,
                module=study.NEW, args=flags + (["--official"] if official else []))


def prescreen():
    records = []
    for ds, n in study.COUNTS.items():
        variants = ["depth2", "depth4", "hidden192", "silu"]
        variants += ["undir_moments"] if ds == study.ROMAN else ["dir_twohop", "dir_one_twohop"]
        for v in variants:
            preset, args = simple_spec(ds, v)
            records.extend(job(ds, v, u, 42, preset, args) for u in range(n))
    return records


def combination():
    records = []
    for ds, n in study.COUNTS.items():
        baseline = [original(ds, "default", u) for u in range(n)]
        scores = {}
        for batch in ("regular", "screen", "mixed"):
            for j in jobs_in(batch):
                if j["dataset"] != ds:
                    continue
                v = j.get("variant", "mixed" if batch == "mixed" else j.get("preset", "default"))
                if v != "default" and v not in scores:
                    scores[v] = pair([original(ds, v, u) for u in range(n)], baseline)
        ranked = [v for v in ordered(scores) if eligible(scores[v])]
        preset = next((v for v in ranked if v in study.REGULAR), None)
        single = next((v for v in ranked if v not in study.REGULAR), None)
        if preset and single:
            args = study.job(ds, single, 0, 42)["args"]
            records.extend(job(ds, "combo_" + preset + "_" + single, u, 42, preset, args) for u in range(n))
    return records


def grouped(phase, ds):
    result = {}
    for j in jobs_in(phase):
        if j["dataset"] == ds:
            result.setdefault(j["variant"], []).append((phase, j))
    for group in result.values():
        group.sort(key=lambda q: q[1]["unit"])
    return result


def screened(ds):
    groups = {**grouped("extras", ds), **grouped("combo", ds)}
    baseline = [original(ds, "default", u) for u in range(study.COUNTS[ds])]
    scores = {v: pair(records, baseline) for v, records in groups.items()}
    best = next((v for v in ordered(scores) if eligible(scores[v])), None)
    return best, scores, groups


def configs(jobs, unit, seed, official=False):
    j = jobs[0][1]
    flags = [f for f in j["args"] if f != "--official"]
    result = job(j["dataset"], j["variant"], unit, seed, j["preset"], flags, official)
    result["module"] = j.get("module", study.NEW)
    return result


def confirm():
    records = []
    for ds, n in study.COUNTS.items():
        best, _, variants = screened(ds)
        if not best:
            continue
        main = grouped("official", ds)
        base = [("default", study.job(ds, "default", 0, 42))]
        entrants = {"default": base, **main, best: variants[best]}
        records.extend(configs(g, u, 342) for g in entrants.values() for u in range(n))
    return records


def confirmed(ds):
    best, metrics, _ = screened(ds)
    new = grouped("extra_confirm", ds)
    if not best:
        return None, {}, new
    m = {v: pair(g, new["default"]) for v, g in new.items()}
    extra = m[best]
    others = [r["mean_pp"] for v, r in m.items() if v != best]
    promoted = eligible(extra) and (extra["mean_pp"] + metrics[best]["mean_pp"]) / 2 >= .20
    return (best if promoted and extra["mean_pp"] > max(others) else None), m, new


def official_extra():
    records = []
    for ds in study.COUNTS:
        best, _, new = confirmed(ds)
        if not best:
            continue
        existing = grouped("official", ds)
        for v in ("default", best):
            if v not in existing:
                records.extend(configs(new[v], u, 42 + u, True) for u in range(10 if ds == study.ROMAN else 3))
    return records


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize():
    replay, lock, summary = [], [], {}
    for ds in study.COUNTS:
        groups = {**grouped("official", ds), **grouped("extra_official", ds)}
        if not groups:
            summary[ds] = dict(winner=None)
            continue
        base = groups["default"]
        scores = {v: pair(g, base, True) for v, g in groups.items() if v != "default"}
        passed = [v for v in ordered(scores) if scores[v]["mean_pp"] >= .20
                  and scores[v]["improved"] >= (7 if ds == study.ROMAN else 2)]
        primary = grouped("official", ds)
        passed.sort(key=lambda v: (-scores[v]["mean_pp"], v not in primary, v))
        summary[ds] = dict(winner=passed[0] if passed else None, all=scores, passed=passed)
        for variant in (["default"] + passed if passed else []):
            for phase, j in groups[variant]:
                val = report((phase, j), True)
                weight = Path("results", phase, j["name"], "checkpoint.pt")
                if sha256(weight) != val["checkpoint_sha256"]:
                    raise ValueError(f"Invalid checkpoint {weight}")
                lock.append({k: val[k] for k in ("dataset", "arm", "preset", "seed", "unit", "checkpoint_sha256",
                                                   "model", "partitions", "parameters", "edges_sha256", "spectral_sha256")}
                            | dict(variant=variant, source=phase, official_validation=val["score"]["correct"],
                                   best_epoch=val["training"]["best_epoch"], extra_features=val.get("extra_features"),
                                   basis_vectors_sha256=val.get("basis_vectors_sha256")))
                replay.append(dict(j, source=phase, args=j["args"] + ["--replay", "--test", "--lock", "combined-lock.json"]))
    provenance = study.lock_provenance(Path("data"), [ds for ds, result in summary.items() if result["winner"]])
    return replay, dict(checkpoints=lock, **provenance), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extras", "combo", "extra_confirm", "extra_official", "combined_replay"))
    args = parser.parse_args()
    actions = {"extras": prescreen, "combo": combination, "extra_confirm": confirm, "extra_official": official_extra}
    if args.action == "combined_replay":
        records, lock, summary = finalize()
        study.emit(Path("combined-lock.json"), lock)
        study.emit(Path("combined-validation.json"), summary)
    else:
        records = actions[args.action]()
    study.emit(Path(args.action + ".json"), records)


if __name__ == "__main__":
    main()
