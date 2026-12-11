"""Round-three manifests and pre-registered paired validation gates."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

ROMAN, ARXIV = "roman-empire", "ogbn-arxiv"
B = "baseline"
S = ("s0", "s1", "s2", "s3")
Q = ("quadratic", "identity")
G = ("gated", "gated_const", "gated_shuffled")
Q_SPLIT = ("nonreturn", "return_only")
S_EXTRA = ("s3_nodecay", "s3_grid")
PRESETS = ("default", "head_half", "kv20", "ffn256")
PHASES = ("s", "q", "s-cross", "conditional", "tune", "official-common", "official-q")
DEV = [(dataset, unit) for dataset, count in ((ROMAN, 3), (ARXIV, 2)) for unit in range(count)]
Q_DEV = [(ARXIV, unit, seed) for unit in range(2) for seed in (142, 143)]
OFFICIAL = [(ROMAN, unit, 42 + unit) for unit in range(10)]
ARXIV_OFFICIAL = [(ARXIV, unit, 42 + unit) for unit in range(3)]


def rows(units, arms, presets=("default",), official=False):
    return [
        dict(dataset=dataset, unit=unit, seed=seed, arm=arm, preset=preset, official=official)
        for dataset, unit, seed in units for arm in arms for preset in presets
    ]


def dev(seed):
    return [(dataset, unit, seed) for dataset, unit in DEV]


REPLAYS = ("replay-common", "replay-q")


def load(root, phase, jobs):
    records = {}
    for job in jobs:
        dataset, unit, seed, arm, preset = (job[k] for k in ("dataset", "unit", "seed", "arm", "preset"))
        stem = f"{dataset}-{arm}-{preset}-u{unit}-s{seed}"
        filename = "official_validation.json" if job["official"] else "development.json"
        path = root / phase / stem / filename
        record = json.loads(path.read_text())
        if record.get("test") is not None:
            raise ValueError(f"Test result supplied to selection gate: {path}")
        if any(record[key] != job[key] for key in ("dataset", "unit", "seed", "arm", "preset")):
            raise ValueError(f"Unexpected run identity: {path}")
        score = record["score"]
        if not 0 <= score["correct"] <= score["total"] or score["total"] <= 0:
            raise ValueError(f"Invalid score counts: {path}")
        records[(dataset, unit, seed, arm, preset)] = record
    return records


def paired(records, left, right, left_preset="default", right_preset="default"):
    pairs = []
    for (dataset, unit, seed, arm, preset), candidate in records.items():
        if arm != left or preset != left_preset:
            continue
        baseline = records[(dataset, unit, seed, right, right_preset)]
        a, b = candidate["score"], baseline["score"]
        if a["total"] != b["total"] or candidate.get("partitions") != baseline.get("partitions"):
            raise ValueError(f"Different paired score partitions for {dataset}/{unit}/{seed}")
        pairs.append(dict(dataset=dataset, unit=unit, seed=seed,
                          delta_pp=100 * (a["correct"] - b["correct"]) / a["total"],
                          candidate_correct=a["correct"], comparator_correct=b["correct"], total=a["total"],
                          candidate_seconds=candidate["training"]["seconds"],
                          comparator_seconds=baseline["training"]["seconds"]))
    summary = {}
    for dataset in sorted({pair["dataset"] for pair in pairs}):
        data = [pair for pair in pairs if pair["dataset"] == dataset]
        units = {
            unit: mean(pair["delta_pp"] for pair in data if pair["unit"] == unit)
            for unit in sorted({pair["unit"] for pair in data})
        }
        deltas = [pair["delta_pp"] for pair in data]
        timing = sum(pair["candidate_seconds"] for pair in data) / sum(pair["comparator_seconds"] for pair in data)
        summary[dataset] = dict(mean_pp=mean(units.values()), unit_means_pp=units,
                                paired_sd_pp=stdev(deltas) if len(deltas) > 1 else None,
                                improved=sum(delta > 0 for delta in deltas), n=len(deltas),
                                worst_pp=min(deltas), time_ratio=timing,
                                cost_stop=timing > 2 and mean(units.values()) < .20)
    return dict(datasets=summary, equal_weight_pp=mean(item["mean_pp"] for item in summary.values()),
                review_pairs=[pair for pair in pairs if pair["delta_pp"] < -1], pairs=pairs)


def common(metric, official=False):
    data = metric["datasets"]
    if set(data) != {ROMAN, ARXIV} or metric["equal_weight_pp"] < .20:
        return False
    if any(item["cost_stop"] for item in data.values()):
        return False
    if official:
        return (data[ROMAN]["mean_pp"] > 0 and data[ARXIV]["mean_pp"] > 0
                and data[ROMAN]["improved"] >= 7 and data[ARXIV]["improved"] >= 2)
    return all(item["mean_pp"] >= -.10 for item in data.values())


def q_pass(metrics, official=False):
    baseline = metrics["versus_baseline"]["datasets"][ARXIV]
    control = metrics["versus_control"]["datasets"][ARXIV]
    if baseline["cost_stop"]:
        return False
    if official:
        return baseline["mean_pp"] >= .20 and baseline["improved"] >= 2 and control["mean_pp"] > 0
    return all(delta > 0 for item in (baseline, control) for delta in item["unit_means_pp"].values())


def best(metrics):
    return max(metrics, key=lambda arm: metrics[arm]["equal_weight_pp"], default=None)


def gate(root, phase):
    jobs = manifest(root, phase)
    if not jobs:
        return dict(phase=phase, runs=0, winner=None)
    records = load(root, phase, jobs)
    result = dict(phase=phase, runs=len(jobs), winner=None)
    if phase in ("q", "official-q"):
        metrics = dict(versus_baseline=paired(records, Q[0], B),
                       versus_control=paired(records, Q[0], Q[1]),
                       control_versus_baseline=paired(records, Q[1], B))
        result.update(metrics=metrics, winner=Q[0] if q_pass(metrics, phase == "official-q") else None)
    elif phase in ("s", "s-cross"):
        arms = [arm for arm in S[2:] if any(job["arm"] == arm for job in jobs)]
        metrics = {arm: paired(records, arm, B) for arm in arms}
        contrasts = {"s3-s2": paired(records, "s3", "s2")}
        if phase == "s":
            contrasts.update({"s2-s1": paired(records, "s2", "s1"), "baseline-s1": paired(records, B, "s1"),
                              "s0-baseline": paired(records, "s0", B), "s1-baseline": paired(records, "s1", B)})
            study = contrasts["s3-s2"]["pairs"]
            reference = contrasts["baseline-s1"]["pairs"]
            keys = ("dataset", "unit", "seed")
            if [tuple(row[k] for k in keys) for row in study] != [tuple(row[k] for k in keys) for row in reference]:
                raise ValueError("Spectral interaction has misaligned paired units")
            contrasts["interaction_pp"] = [
                dict(dataset=a["dataset"], unit=a["unit"], seed=a["seed"], delta_pp=a["delta_pp"]-b["delta_pp"])
                for a, b in zip(study, reference)
            ]
        candidates = {arm: metric for arm, metric in metrics.items() if common(metric)}
        winner = best(candidates)
        if phase == "s-cross" and gate(root, "s")["winner"] != winner:
            result["ordering_uncertain"] = True
            winner = None
        result.update(metrics=metrics, contrasts=contrasts, winner=winner)
    elif phase == "conditional":
        arms = tuple(dict.fromkeys(job["arm"] for job in jobs if job["arm"] != B))
        metrics = {arm: paired(records, arm, B) for arm in arms}
        if G[0] in arms:
            contrasts = {arm: paired(records, G[0], arm) for arm in G[1:]}
            passes = common(metrics[G[0]]) and all(m["equal_weight_pp"] > 0 for m in contrasts.values())
            result.update(contrasts=contrasts, winner=G[0] if passes else None)
        elif Q[0] in arms:
            result["contrasts"] = {arm: paired(records, arm, Q[0]) for arm in Q_SPLIT}
        else:
            result["contrasts"] = {arm: paired(records, arm, "s3") for arm in S_EXTRA}
        result["metrics"] = metrics
    elif phase == "tune":
        arm = next(job["arm"] for job in jobs if job["arm"] != B)
        choices = {}
        for model in (B, arm):
            choices[model] = {}
            for dataset in (ROMAN, ARXIV):
                scores = {}
                for preset in PRESETS:
                    values = [rec["score"]["correct"] / rec["score"]["total"]
                              for (data, _, _, name, config), rec in records.items()
                              if (data, name, config) == (dataset, model, preset)]
                    scores[preset] = mean(values)
                choices[model][dataset] = max(scores, key=scores.get)
        selected = {
            (dataset, unit, seed, name, "default"): rec
            for (dataset, unit, seed, name, preset), rec in records.items()
            if preset == choices[name][dataset]
        }
        metric = paired(selected, arm, B)
        result.update(choices=choices, winner=arm if common(metric) else None,
                      metrics=dict(tuned=metric, controlled=paired(records, arm, B)))
    else:
        arm = next(job["arm"] for job in jobs if job["arm"] != B)
        normalized = {(d, u, s, a, "default"): rec for (d, u, s, a, _), rec in records.items()}
        metric = paired(normalized, arm, B)
        result.update(metrics=metric, winner=arm if common(metric, official=True) else None)
    return result


def manifest(root, phase):
    if phase in REPLAYS:
        source = phase.replace("replay-", "official-")
        decision = gate(root, source)
        if not decision["winner"]:
            return []
        jobs = manifest(root, source)
        records = load(root, source, jobs)
        return [
            dict(job, source_phase=source, replay=True, test=True,
                 checkpoint_sha256=record["checkpoint_sha256"],
                 model=record["model"], parameters=record["parameters"])
            for job in jobs if job["arm"] in (B, decision["winner"])
            for record in [records[tuple(job[k] for k in ("dataset", "unit", "seed", "arm", "preset"))]]
        ]
    if phase == "s":
        return rows(dev(42), (B, *S))
    if phase == "q":
        return rows(Q_DEV, (B, *Q))
    if phase == "s-cross":
        return rows(dev(142), (B, *S[2:])) if gate(root, "s")["winner"] else []
    if phase == "conditional":
        spectral = gate(root, "s-cross")["winner"]
        if spectral == "s3":
            return rows(dev(142), (B, "s3", *S_EXTRA))
        if gate(root, "q")["winner"]:
            return rows(Q_DEV, (B, Q[0], *Q_SPLIT))
        return rows(dev(42), (B, *G)) if not spectral else []
    if phase == "official-q":
        return rows(ARXIV_OFFICIAL, (B, *Q), official=True) if gate(root, "q")["winner"] else []
    spectral = gate(root, "s-cross")["winner"]
    contender = spectral or gate(root, "conditional")["winner"]
    if not contender:
        return []
    if phase == "tune":
        return rows(dev(42), (B, contender), PRESETS)
    tuned = gate(root, "tune")
    chosen = tuned.get("choices") if tuned["winner"] else None
    return [
        row for dataset, unit, seed in (*OFFICIAL, *ARXIV_OFFICIAL)
        for arm in (B, contender)
        for row in rows([(dataset, unit, seed)], (arm,),
                        (chosen[arm][dataset],) if chosen else ("default",), official=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "gate"))
    parser.add_argument("phase", choices=PHASES + REPLAYS)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lock-out", type=Path, help="Write the checkpoint lock required for a replay manifest")
    args = parser.parse_args()
    if args.command == "gate" and args.phase in REPLAYS:
        parser.error("replay phases generate manifests only")
    result = (manifest if args.command == "manifest" else gate)(args.root, args.phase)
    if args.phase in REPLAYS and result:
        if args.lock_out is None:
            parser.error("a nonempty replay manifest requires --lock-out")
        keys = ("dataset", "unit", "seed", "arm", "preset", "checkpoint_sha256", "model", "parameters")
        checkpoints = [{key: job[key] for key in keys} for job in result]
        args.lock_out.write_text(json.dumps(dict(checkpoints=checkpoints), indent=2) + "\n", encoding="utf-8")
        for job in result:
            job["lock"] = args.lock_out.name
            del job["model"], job["parameters"]
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
