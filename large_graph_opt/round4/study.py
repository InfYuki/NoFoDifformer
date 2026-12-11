"""Generate Round 4 jobs and select configurations by paired validation counts."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev


ROMAN, ARXIV = "roman-empire", "ogbn-arxiv"
COUNTS = {ROMAN: 3, ARXIV: 2}
BASE = "default"
REGULAR = (BASE, "head_half", "kv20", "ffn256")
OPTIONS = {
    "nodecay": ("--freq-no-decay",),
    "k1": ("--k", "1"), "k2": ("--k", "2"),
    "nf4": ("--num-freq", "4"), "nf16": ("--num-freq", "16"),
    "group4": ("--augment", "group4"), "local_readout": ("--augment", "local_readout"),
    "lr003": ("--lr", "0.003"), "lr0075": ("--lr", "0.0075"), "wd1e4": ("--decay", "0.0001"),
}
FEATURES = {ROMAN: ("neighbor_delta",), ARXIV: ("dir_degree", "dir_means", "undir_moments")}
CONTROL = "undir_moments"
OLD = "large_graph_opt.round3.run"
NEW = "large_graph_opt.round4.run"
IDENTITY = ("dataset", "unit", "seed", "arm", "preset")


def job(dataset, variant, unit, seed, *, official=False):
    preset = variant if variant in REGULAR else BASE
    settings = list(OPTIONS.get(variant, ()))
    if variant == "mixed":
        settings = ["--basis", f"data/round4_basis/{dataset}/mixed.npz"]
    elif variant in FEATURES[dataset]:
        settings = ["--extra-features", f"data/extra/{dataset}-{variant}.npy"]
    elif variant not in REGULAR and variant not in OPTIONS:
        raise ValueError(f"Unknown variant {dataset}/{variant}")
    return dict(name=f"{dataset}-{variant}-u{unit}-s{seed}", dataset=dataset, variant=variant,
                unit=unit, seed=seed, arm="baseline" if dataset == ROMAN else "quadratic",
                preset=preset, module=OLD if variant in REGULAR else NEW,
                args=settings + (["--official"] if official else []))


def initial(phase):
    result = []
    for dataset, count in COUNTS.items():
        by_phase = {"regular": REGULAR, "mixed": ("mixed",), "screen": (*OPTIONS, *FEATURES[dataset])}
        for variant in by_phase[phase]:
            result.extend(job(dataset, variant, unit, 42) for unit in range(count))
    return result


def encoded(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def emit(path, value):
    content = encoded(value)
    if path is None:
        print(content, end="")
        return
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to change existing output {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(content)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(None)
def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def hash_value(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@lru_cache(None)
def feature_signature(path):
    import numpy as np
    array = np.ascontiguousarray(np.load(path, mmap_mode="r", allow_pickle=False))
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=hashlib.sha256(array.data).hexdigest())


@lru_cache(None)
def basis_signature(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as basis:
        return tuple(hashlib.sha256(np.ascontiguousarray(basis[k], dtype=np.float32).data).hexdigest()
                     for k in ("e", "u"))


def valid_count(score):
    correct, total = score["correct"], score["total"]
    return (type(correct) is int and type(total) is int and 0 <= correct <= total and total > 0
            and math.isclose(score["accuracy"], correct / total, abs_tol=1e-7))


def validate_config(record, item, data):
    variant, dataset = item["variant"], item["dataset"]
    model, training = record["model"], record["training"]
    expected = dict(k={"k1": 1, "k2": 2}.get(variant, 3),
                    num_freq={"nf4": 4, "nf16": 16}.get(variant, 8), nlayer=3,
                    hidden_dim=128, Omega=50., delta_min=.25, preset=item["preset"])
    lr = {"lr003": .003, "lr0075": .0075}.get(variant, .005)
    decay = .0001 if variant == "wd1e4" else .0005
    if item["module"] == NEW:
        expected.update(augment=variant if variant in ("group4", "local_readout") else "none",
                        freq_no_decay=variant == "nodecay", lr=lr, decay=decay)
        check(record["basis_rank"] == 32, f"Invalid spectral rank for {item['name']}")
        check(record["basis_source"] == ("external" if variant == "mixed" else "official_cache"),
              f"Unexpected basis source for {item['name']}")
        if variant == "mixed":
            features = basis_signature(data / "round4_basis" / dataset / "mixed.npz")
            check((record["spectral_sha256"], record["basis_vectors_sha256"]) == features,
                  f"Wrong mixed spectral inputs for {item['name']}")
        features = (feature_signature(data / "extra" / f"{dataset}-{variant}.npy")
                    if variant in FEATURES[dataset] else None)
        check(record["extra_features"] == features, f"Unexpected feature input for {item['name']}")
    check(all(model.get(k) == v for k, v in expected.items()), f"Wrong model configuration for {item['name']}")
    check(training["lr"] == lr and training["decay"] == decay, f"Wrong optimizer for {item['name']}")


def load_record(root, data, phase, item):
    official = "--official" in item["args"]
    name = item["name"]
    directory = root / phase / name
    record = read(directory / ("official_validation.json" if official else "development.json"))
    check("test" not in record, f"Unexpected test field in validation record {name}")
    check(all(record[k] == item[k] for k in IDENTITY), f"Run identity mismatch for {name}")
    partitions = record["partitions"]
    check(set(partitions) == ({"train", "early"} if official else {"train", "early", "dev"}),
          f"Unexpected partitions for {name}")
    check(all(hash_value(p["sha256"]) and p["nodes"] > 0 for p in partitions.values()), f"Invalid partition {name}")
    for k, part in (("selection", "early"), ("score", "early" if official else "dev")):
        check(valid_count(record[k]) and record[k]["total"] == partitions[part]["nodes"],
              f"Incorrect counts for {name}/{k}")
    if official:
        check(record["selection"] == record["score"], f"Official validation scores differ for {name}")
    training = record["training"]
    check(training["model"] == record["model"] and training["partitions"] == partitions,
          f"Training metadata mismatch for {name}")
    check(math.isfinite(training["seconds"]) and training["seconds"] > 0, f"Invalid timing for {name}")
    roman = item["dataset"] == ROMAN
    budget = (2000 if roman else 1000) if official else (1200 if roman else 700)
    patience = (300 if official else 200) if roman else 100
    check((training["budget"], training["patience"]) == (budget, patience)
          and 0 < training["best_epoch"] <= training["epochs"] <= budget, f"Wrong epoch budget for {name}")
    check(record["split"] == (item["unit"] if official and roman else 0), f"Wrong official split for {name}")
    check(record["partition_seed"] == (42 + item["unit"] if roman and not official else None),
          f"Wrong partition seed for {name}")
    check(record["parameters"] > 0 and all(hash_value(record[k]) for k in
                                           ("edges_sha256", "spectral_sha256", "checkpoint_sha256")),
          f"Invalid metadata for {name}")
    validate_config(record, item, data)
    check(digest(directory / "checkpoint.pt") == record["checkpoint_sha256"], f"Checkpoint hash mismatch for {name}")
    return record


def records_for(root, data, phases):
    records = {}
    for phase, items in phases:
        for item in items:
            key = (item["dataset"], item["variant"], item["unit"], item["seed"])
            check(key not in records, f"Duplicate training key {key}")
            records[key] = load_record(root, data, phase, item)
    return records


def paired(records, dataset, variant, reference=BASE, *, metric="score"):
    pairs = []
    for (d, v, unit, seed), record in records.items():
        if (d, v) != (dataset, variant):
            continue
        base = records[(d, reference, unit, seed)]
        partition_fields = ("partitions", "split", "edges_sha256", "precision")
        if variant != "mixed" and reference != "mixed":
            partition_fields += ("spectral_sha256",)
        check(all(record[k] == base[k] for k in partition_fields), f"Incompatible pair {d}/{v}/{unit}/{seed}")
        a, b = record[metric], base[metric]
        check(a["total"] == b["total"], f"Different scoring nodes for {d}/{v}/{unit}/{seed}")
        pairs.append(dict(unit=unit, seed=seed, correct=a["correct"], reference_correct=b["correct"],
                          total=a["total"], delta_pp=100*(a["correct"]-b["correct"])/a["total"],
                          seconds=record["training"]["seconds"], reference_seconds=base["training"]["seconds"]))
    check(pairs, f"No pairs for {dataset}/{variant}")
    pairs.sort(key=lambda p: (p["unit"], p["seed"]))
    deltas = [p["delta_pp"] for p in pairs]
    units = {u: mean(p["delta_pp"] for p in pairs if p["unit"] == u) for u in sorted({p["unit"] for p in pairs})}
    effect = mean(units.values())
    seconds = sum(p["seconds"] for p in pairs)
    ratio = seconds / sum(p["reference_seconds"] for p in pairs)
    target = [100*p["correct"]/p["total"] for p in pairs]
    baseline = [100*p["reference_correct"]/p["total"] for p in pairs]
    def sd(values):
        return stdev(values) if len(values) > 1 else None
    return dict(mean_pp=effect, paired_sd_pp=sd(deltas), worst_pp=min(deltas), positive=sum(x > 0 for x in deltas),
                n=len(pairs), unit_means_pp=units, candidate_accuracy_pct=mean(target), candidate_sd_pct=sd(target),
                reference_accuracy_pct=mean(baseline), reference_sd_pct=sd(baseline), total_seconds=seconds,
                time_ratio=ratio, cost_stop=ratio > 2 and effect < .20, pairs=pairs)


def rank(metrics, eligible):
    return sorted(eligible, key=lambda variant: (-metrics[variant]["mean_pp"], metrics[variant]["total_seconds"]))


def selected_jobs(selected, official=False):
    jobs = []
    for dataset, variants in selected.items():
        if not variants:
            continue
        count = (10 if dataset == ROMAN else 3) if official else COUNTS[dataset]
        for variant in (BASE, *variants):
            for unit in range(count):
                jobs.append(job(dataset, variant, unit, 42 + unit if official else 242, official=official))
    return jobs


def lock_provenance(data, active):
    code = Path(__file__).resolve().parents[2]
    sources = ("large_graph_opt/round4/study.py", "large_graph_opt/round4/run.py",
               "large_graph_opt/round4/enhancements.py", "large_graph_opt/round3/run.py",
               "large_graph_opt/round3/operators.py", "large_graph_opt/round2/splits.py",
               "large_graph_opt/features.py", "models/model_DTGFKAN.py", "models/nofo_multiscale.py",
               "scripts/train.py", "scripts/official_data.py")
    source_digests = {}
    for relative in sources:
        for folder in (code, code / "src"):
            path = folder / relative
            if path.is_file():
                source_digests[str(path.relative_to(code).as_posix())] = digest(path)
                break
    data_digests = {}
    for dataset in active:
        for filename in ("graph.pt", "splits.npz", "metadata.json"):
            path = data / "nofo_cache" / dataset / filename
            if path.is_file():
                data_digests[path.relative_to(data).as_posix()] = digest(path)
    return dict(lock_time_source_sha256=source_digests, cached_data_sha256=data_digests)


def run_decision(args):
    root = args.root
    data = args.data_root if args.data_root is not None else root.parent / "data"
    check(args.phase not in ("regular", "mixed"), "Summaries start after the complete screen")
    screen = records_for(root, data, [(p, initial(p)) for p in ("regular", "screen", "mixed")])
    metrics, selected = {}, {}
    for dataset in COUNTS:
        variants = (*REGULAR[1:], "mixed", *OPTIONS, *FEATURES[dataset])
        metrics[dataset] = {v: paired(screen, dataset, v) for v in variants}
        eligible = [v for v in variants if metrics[dataset][v]["mean_pp"] > 0
                    and not metrics[dataset][v]["cost_stop"]]
        selected[dataset] = rank(metrics[dataset], eligible)[:2]
    if args.phase == "screen":
        emit(args.out, dict(phase="screen", runs=len(screen), metrics=metrics, selected=selected,
                            dir_means_vs_undir_moments=paired(screen, ARXIV, "dir_means", CONTROL)))
        return
    confirm_jobs = selected_jobs(selected)
    if args.phase == "confirm" and args.command == "manifest":
        emit(args.out, confirm_jobs)
        return
    confirmed = records_for(root, data, [("confirm", confirm_jobs)])
    combined = {**screen, **confirmed}
    new, pooled, finalists = {}, {}, {}
    for dataset, variants in selected.items():
        new[dataset] = {v: paired(confirmed, dataset, v) for v in variants}
        pooled[dataset] = {v: paired(combined, dataset, v) for v in variants}
        for variant in variants:
            for unit in range(COUNTS[dataset]):
                for arm in (BASE, variant):
                    a, b = (combined[(dataset, arm, unit, s)] for s in (42, 242))
                    check(all(a.get(k) == b.get(k) for k in ("partitions", "model", "edges_sha256",
                              "spectral_sha256", "basis_vectors_sha256", "extra_features", "parameters")),
                          f"Changed data/model across initializations for {dataset}/{arm}/{unit}")
        eligible = [v for v in variants if new[dataset][v]["mean_pp"] > 0 and not new[dataset][v]["cost_stop"]
                    and pooled[dataset][v]["mean_pp"] >= .20]
        finalists[dataset] = rank(pooled[dataset], eligible)[:1]
    if args.phase == "confirm":
        emit(args.out, dict(phase="confirm", runs=len(confirmed), new_seed=new, combined=pooled, selected=finalists))
        return
    official_jobs = selected_jobs(finalists, official=True)
    if args.phase == "official" and args.command == "manifest":
        emit(args.out, official_jobs)
        return
    official = records_for(root, data, [("official", official_jobs)])
    metrics, winners = {}, {}
    for dataset, variants in finalists.items():
        metrics[dataset] = {v: paired(official, dataset, v) for v in variants}
        winners[dataset] = [v for v, m in metrics[dataset].items() if m["mean_pp"] >= .20
                            and m["positive"] >= (7 if dataset == ROMAN else 2) and not m["cost_stop"]]
    if args.phase == "official":
        emit(args.out, dict(phase="official", runs=len(official), metrics=metrics, selected=winners))
        return
    replay_jobs = [item for item in official_jobs if winners[item["dataset"]]]
    checks = []
    for item in replay_jobs:
        record = official[(item["dataset"], item["variant"], item["unit"], item["seed"])]
        path = root / "official" / item["name"] / "official_validation.json"
        checks.append(dict(**{k: record[k] for k in (*IDENTITY, "parameters", "model", "partitions",
                                                    "edges_sha256", "spectral_sha256", "checkpoint_sha256")},
                           variant=item["variant"], name=item["name"], module=item["module"], args=item["args"],
                           best_epoch=record["training"]["best_epoch"], validation_sha256=digest(path),
                           validation_correct=record["score"]["correct"], validation_total=record["score"]["total"]))
    lock = dict(phase="official", selected=winners, checkpoints=checks,
                **lock_provenance(data, [d for d, wins in winners.items() if wins]))
    if args.command == "manifest":
        check(args.lock_out is not None, "A replay manifest requires --lock-out")
        emit(args.lock_out, lock)
        emit(args.out, [dict(item, source="official", args=[*item["args"], "--replay", "--test",
                                                             "--lock", str(args.lock_out)]) for item in replay_jobs])
        return
    check(args.lock_out is not None and read(args.lock_out) == lock, "Supply original official lock via --lock-out")
    for item in replay_jobs:
        record = official[(item["dataset"], item["variant"], item["unit"], item["seed"])]
        replay = read(root / "official" / item["name"] / "official_test.json")
        check(all(record[k] == replay[k] for k in (*IDENTITY, "checkpoint_sha256")), f"Wrong replay {item['name']}")
        check(all(replay["valid"][k] == record["score"][k] for k in ("correct", "total")),
              f"Frozen validation did not reproduce for {item['name']}")
        check(valid_count(replay["test"]), f"Invalid test counts for {item['name']}")
        record["test"] = replay["test"]
    test_metrics = {d: {v: paired(official, d, v, metric="test") for v in wins} for d, wins in winners.items()}
    emit(args.out, dict(phase="replay", runs=len(replay_jobs), lock_sha256=digest(args.lock_out),
                        selected=winners, metrics=test_metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "summarize"))
    parser.add_argument("phase", choices=("regular", "screen", "mixed", "confirm", "official", "replay"))
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--data-root", type=Path, help="Canonical data directory, defaults to ROOT/../data")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lock-out", type=Path)
    args = parser.parse_args()
    if args.command == "manifest" and args.phase in ("regular", "screen", "mixed"):
        emit(args.out, initial(args.phase))
        return
    run_decision(args)


if __name__ == "__main__":
    main()
