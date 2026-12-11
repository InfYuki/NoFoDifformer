"""Audit a completed round-six stage and export per-training and paired evidence."""

import argparse
import io
import json
import math
import pickle
import zipfile
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

from large_graph_opt.round4.report import digest, groups, load, pairs, require, score, summary, verify_run, write_csv, write_json
from large_graph_opt.round6 import study


PHASES = (*study.FIRST, "combo", "confirm", "official", "replay")
IDENTITY = ("dataset", "arm", "preset", "unit", "seed")


class TensorPlaceholder:
    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


class MetadataReader(pickle.Unpickler):
    """Read scalar metadata without importing torch or materializing any storage."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" or module.startswith(("torch.", "torch_npu.")):
            return TensorPlaceholder
        raise ValueError(f"Unexpected checkpoint global {module}.{name}")

    def persistent_load(self, key):
        require(key[0] == "storage", "Expected a tensor storage reference")
        return None


def checkpoint_metadata(path):
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        require(len(names) == 1, f"Missing torch metadata in {path}")
        record = MetadataReader(io.BytesIO(archive.read(names[0]))).load()
    require(bool(record["weights"]), f"Empty weights in {path}")
    return record["metadata"], record["epoch"]


def option(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


def check_exit(root, phase, job):
    path = root / "logs" / phase / (job["name"] + ".exit.json")
    result = load(path)
    cmd, device = result["cmd"], result["device"]
    require(result["code"] == 0 and type(device) is int and 0 <= device < 16, str(path))
    edges = "roman_empire.npz" if job["dataset"] == study.ROMAN else "arxiv_edges.npz"
    suffix = ("results", job.get("source", phase), job["name"])
    target = option(cmd, "--out")
    require(target is not None and Path(target).parts[-3:] == suffix, f"Unexpected output in {path}")
    expected = ["-Bu", "-m", job["module"], "--dataset", job["dataset"], "--unit", str(job["unit"]),
                "--seed", str(job["seed"]), "--arm", job["arm"], "--preset", job["preset"], "--root", "data",
                "--edges", f"data/{edges}", "--out", target, "--device", f"npu:{device}", *job["args"]]
    require(cmd[1:] == expected, f"Dispatched configuration differs in {path}")
    return device


@lru_cache(maxsize=None)
def file_hash(path):
    return digest(path)


def check_training(root, phase, job):
    item = verify_run(root, phase, job)
    row, rec = item["row"], item["rec"]
    folder, name = item["valpath"].parent, job["name"]
    row["device"] = check_exit(root, phase, job)
    row["exit_code"] = 0
    training = load(folder / "training.json")
    trace = training.pop("trace")
    training.pop("spectral_trace", None)
    require(training == rec["training"], f"Training record differs in {name}")
    meta, epoch = checkpoint_metadata(folder / "checkpoint.pt")
    require(meta == {k: v for k, v in rec.items() if k not in {"selection", "score", "training", "checkpoint_sha256"}}
            and epoch == row["best_epoch"], f"Checkpoint metadata differs in {name}")
    require(all(training[k] == v for k, v in meta.items()), f"Training metadata differs in {name}")

    roman, official = row["dataset"] == study.ROMAN, phase == "official"
    budget = (2000 if roman else 1000) if official else (1200 if roman else 700)
    patience = (300 if official else 200) if roman else 100
    require((row["budget"], row["patience"]) == (budget, patience), f"Budget differs in {name}")
    require(len(trace) == row["epochs"] and [t["epoch"] for t in trace] == list(range(1, len(trace)+1)),
            f"Truncated epochs in {name}")
    correct = [t["selection_correct"] for t in trace]
    require(max(correct) == row["selection_correct"] and correct.index(max(correct)) + 1 == epoch,
            f"First best selection epoch differs in {name}")
    best_loss, stale = math.inf, 0
    for t in trace:
        loss = t["selection_ce"]
        require(math.isfinite(loss) and math.isfinite(t["train_ce"]) and stale < patience, f"Invalid trace in {name}")
        stale = 0 if loss < best_loss else stale + 1
        best_loss = min(best_loss, loss)
    require(len(trace) == budget or stale == patience, f"Incomplete training in {name}")
    for field in ("seconds", "total_seconds", "forward_backward_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
        require(math.isfinite(row[field]) and row[field] > 0, f"Invalid {field} in {name}")

    args, cfg, ds = job["args"], rec["model"], row["dataset"]
    arch = option(args, "--variant", "none")
    expected = dict(architecture="band_residual", nlayer=int(option(args, "--graph-depth")),
                    hidden_dim=int(option(args, "--hidden-dim")), ffn_width=int(option(args, "--ffn-width")),
                    lr=float(option(args, "--lr", .005)), decay=float(option(args, "--decay", .0005)),
                    augment=arch, k=3, num_freq=8, num_layers=1, nheads=2)
    require(all(cfg[k] == v for k, v in expected.items()) and row["parameters"] > 0, f"Model differs in {name}")
    if job["module"].endswith("round6.run"):
        require(rec["variant"] == row["variant"] and rec["architecture_variant"] == arch, f"Variant differs in {name}")
        drop = rec["effective_dropout"]
        base_p = .45 if roman else .30
        block = float(option(args, "--block-dropout", .4))
        wanted = dict(input=float(option(args, "--input-dropout", base_p)), readout=base_p,
                      attention_output=block, ffn_output=block, kv=0. if arch == "anchor_replace" else .4,
                      propagation=0.)
        require(drop == wanted, f"Effective dropout differs in {name}")
    require(row["lr"] == cfg["lr"] and row["decay"] == cfg["decay"], f"Optimizer differs in {name}")
    require(rec["split"] == (row["unit"] if roman and official else 0), f"Split differs in {name}")
    require(all(p["nodes"] > 0 and len(p["sha256"]) == 64 for p in rec["partitions"].values()), f"Invalid partitions {name}")
    edge = "roman_empire.npz" if roman else "arxiv_edges.npz"
    require(row["edges_sha256"] == file_hash(root / "data" / edge), f"Graph differs in {name}")
    file = option(args, "--extra-features")
    extra = rec["extra_features"]
    if file:
        feature = Path(file).stem.removeprefix(ds + "-")
        record = load(root / "features" / f"{ds}-walk.json")[feature]
        require(extra["sha256"] == record["sha256"] and extra["shape"][1] == record["columns"], f"Feature differs in {name}")
    else:
        require(extra is None, f"Unexpected input in {name}")
    if arch in ("full_fixed", "full_learned"):
        require(rec["full_spectrum_cache_sha256"] == file_hash(root / "features" / f"{ds}-full-spectrum-m12-d24.npy"),
                f"Chebyshev cache differs in {name}")
    row.update(graph_depth=cfg["nlayer"], hidden_dim=cfg["hidden_dim"], ffn_budget_width=cfg["ffn_width"],
               official_year_feature="citation_age" in row["variant"].split("+"),
               extra_features_sha256=extra["sha256"] if extra else None,
               full_spectrum_sha256=rec.get("full_spectrum_cache_sha256"),
               basis_vectors_sha256=rec["basis_vectors_sha256"], model_json=json.dumps(cfg, sort_keys=True),
               effective_dropout_json=json.dumps(rec.get("effective_dropout"), sort_keys=True))
    return item


def metrics(items, stage, details, metric="score", reference="baseline"):
    base = {(i["row"]["dataset"], i["row"]["unit"], i["row"]["seed"]): i for i in items if i["row"]["variant"] == reference}
    result = {ds: {} for ds in study.UNITS}
    for (ds, variant), batch in groups(items).items():
        if variant == reference:
            continue
        ps = pairs(batch, base, metric)
        for p in ps:
            p["stage"] = stage
        details.extend(ps)
        s = summary(ps)
        acc = [100 * p["reference_correct"] / p["total"] for p in ps]
        s.update(reference_mean_accuracy=mean(acc), reference_sd_accuracy=stdev(acc) if len(acc)>1 else None,
                 pairs=[dict(unit=p["unit"], seed=p["seed"], correct=p["candidate_correct"], reference=p["reference_correct"],
                             total=p["total"], pp=p["delta_pp"]) for p in ps])
        result[ds][variant] = s
    return result


def mechanism_controls(train, details):
    out = []
    for candidate, control in (("anchor_diff", "anchor_mean"), ("node_fourier", "node_gelu"),
                               ("node_fourier", "node_fourier_fixed"), ("full_learned", "full_fixed")):
        for stage, phases in (("screen", study.FIRST), ("confirm", ["confirm"]), ("official", ["official"])):
            rows = [i for i in train.values() if i["row"]["phase"] in phases and i["row"]["variant"] in (candidate, control)]
            for ds in study.UNITS:
                sample = [i for i in rows if i["row"]["dataset"] == ds]
                if {i["row"]["variant"] for i in sample} == {candidate, control}:
                    effect = metrics(sample, stage + "_control", details, reference=control)[ds][candidate]
                    out.append(dict(stage=stage, dataset=ds, variant=candidate, reference=control, **effect))
    return out


def ranked(scores, predicate):
    return sorted((v for v in scores if predicate(v)), key=lambda v: (-scores[v], v))


def expected_next(ds, phase, stages):
    first = {v: m["mean_pp"] for v, m in stages["screen"][ds].items()}
    if phase == "combo":
        leaders = []
        for family in ((*study.CAP[ds], *study.DEPTH_TAIL[ds]), (*study.ARCH, *study.EXT),
                       (*study.FEATURE, "citation_age"), study.REG):
            members = ranked(first, lambda v: v in family and first[v] > 0)
            leaders.extend(members[:1])
        chosen = ranked(first, lambda v: v in leaders)[:2]
        return ["+".join(chosen)] if len(chosen) == 2 else []
    if phase == "confirm":
        selected = ranked(first, lambda v: first[v] > 0)[:4]
    elif phase == "official":
        second = stages["confirm"][ds]
        avg = {v: (first[v] + m["mean_pp"])/2 for v,m in second.items()}
        selected = ranked(avg, lambda v: second[v]["mean_pp"] > 0 and avg[v] >= .10)[:2]
    else:
        official = stages["official"][ds]
        scores = {v: m["mean_pp"] for v, m in official.items()}
        selected = ranked(scores, lambda v: scores[v] > 0 and official[v]["positive"] >= (6 if ds == study.ROMAN else 2))[:1]
    return ["baseline", *selected] if selected else []


def expected_manifest(phase, stages):
    if phase in study.FIRST:
        return study.make(phase)
    result=[]
    official = phase in ("official", "replay")
    for ds, units in study.UNITS.items():
        for variant in expected_next(ds, phase, stages):
            for unit in range((10 if ds == study.ROMAN else 3) if official else units):
                seed = 42+unit if official else (study.REPEAT if phase == "confirm" else study.SEED)
                j = study.job(ds, variant, unit, seed, official)
                if phase == "replay":
                    j.update(source="official", args=[*j["args"], "--replay", "--test", "--lock", "test-lock.json"])
                result.append(j)
    return result


def compare_summary(path, stage):
    measured = {ds: {v: dict(mean=m["mean_pp"], wins=m["positive"], pairs=m["pairs"]) for v,m in variants.items()}
                for ds, variants in stage.items()}
    require(measured == load(path), f"Stored decision scores differ in {path}")


def check_replay(root, jobs, trained):
    path = root / "test-lock.json"
    locked = load(path)["checkpoints"]
    key = lambda r: (r["dataset"], r["variant"], r["unit"], r["seed"])
    entries = {key(r): r for r in locked}
    require(len(entries) == len(locked) == len(jobs) and set(entries) == {key(j) for j in jobs}, "Lock membership differs")
    files, items = set(), []
    lock_sha = file_hash(path)
    for j in jobs:
        item, record = trained[j["name"]], entries[key(j)]
        row, rec = item["row"], item["rec"]
        device = check_exit(root, "replay", j)
        require(all(record[k] == rec[k] for k in (*IDENTITY, "partitions", "checkpoint_sha256"))
                and record["validation_sha256"] == row["validation_sha256"], f"Invalid lock {j['name']}")
        testfile = item["valpath"].with_name("official_test.json")
        files.add(testfile)
        replay = load(testfile)
        require(all(replay[k] == rec[k] for k in (*IDENTITY, "checkpoint_sha256"))
                and score(replay["valid"], testfile) == score(rec["score"], testfile), f"Replay mismatch {testfile}")
        if j["module"].endswith("round6.run"):
            require(replay["variant"] == j["variant"] and replay["lock_sha256"] == lock_sha, f"Replay lock mismatch {testfile}")
        k, n = score(replay["test"], testfile)
        rec["test"] = replay["test"]
        row.update(test_correct=k, test_total=n, test_accuracy=k/n, test_sha256=digest(testfile), replay_device=device)
        items.append(item)
    require(files == set((root / "results").glob("*/*/official_test.json")), "Test records outside locked replay set")
    return items


def render(decision):
    lines = ["# 第六轮配对审计", "", f"已核验 {decision['training_count']} 次训练和 {decision['replay_count']} 份锁后测试。",
             "初筛与复验分别使用种子 642、742。Roman 官方阶段覆盖十个划分，种子 42–51；arxiv 种子 42–44 共享官方时间划分及验证、测试节点。",
             "arxiv 的 citation_age 使用官方论文年份和引用边，含该项的组合也使用年份。按单位等权，± 表示样本标准差。历史成绩独立于本轮，所有增量均配对本轮同期参照。",
             "", "| 阶段 | 数据集 | 候选 | 参照准确率 % | 候选准确率 % | 配对差 pp | 改善 |", "|---|---|---|---:|---:|---:|---:|"]
    for stage, dsresults in decision["stages"].items():
        for ds, variants in dsresults.items():
            for v,m in sorted(variants.items(), key=lambda kv: -kv[1]["mean_pp"]):
                lines.append(f"| {stage} | {ds} | {v} | {m['reference_mean_accuracy']:.2f} ± {m['reference_sd_accuracy']:.2f} | "
                             f"{m['mean_accuracy']:.2f} ± {m['sd_accuracy']:.2f} | {m['mean_pp']:+.3f} ± {m['paired_sd']:.3f} | {m['positive']}/{m['n']} |")
    lines.extend(["", "## 官方验证锁定结果", ""])
    for ds, winner in decision["locked_winner"].items():
        if winner:
            status = f"锁定 {winner}，已与同期参照完成测试重放"
        elif decision["stages"]["official"][ds]:
            status = "止于官方验证，无锁后测试成绩"
        elif decision["stages"]["confirm"][ds]:
            status = "止于新种子复验，无官方验证或锁后测试成绩"
        else:
            status = "止于开发初筛，无后续阶段成绩"
        lines.append(f"- {ds} {status}。")
    lines.extend(["", "## 同单位的机制对照", "", "| 阶段 | 数据集 | 候选 | 对照 | 配对差 pp | 改善 |",
                  "|---|---|---|---|---:|---:|"])
    for m in decision["controls"]:
        lines.append(f"| {m['stage']} | {m['dataset']} | {m['variant']} | {m['reference']} | "
                     f"{m['mean_pp']:+.3f} ± {m['paired_sd']:.3f} | {m['positive']}/{m['n']} |")
    return "\n".join(lines) + "\n"


def run(root, out):
    train, stages, details, manifests = {}, {}, [], {}
    file_hash.cache_clear()
    for phase in PHASES:
        path = root / (phase + ".json")
        jobs = load(path)
        by_name = lambda js: {j["name"]: j for j in js}
        require(len(by_name(jobs)) == len(jobs) and by_name(jobs) == by_name(expected_manifest(phase, stages)),
                f"Roster differs from registered decisions in {path}")
        names = {p.name.removesuffix(".exit.json") for p in (root / "logs" / phase).glob("*.exit.json")}
        require(names == set(by_name(jobs)), f"Exit roster differs in {phase}")
        manifests[phase] = {"jobs": len(jobs), "sha256": digest(path)}
        if phase == "replay":
            items = check_replay(root, jobs, train)
            stages["test"] = metrics(items, "test", details, "test")
            break
        batch = [check_training(root, phase, j) for j in jobs]
        require(not (set(train) & set(by_name(jobs))), f"Duplicated training identities in {phase}")
        train.update({i["row"]["name"]: i for i in batch})
        if phase == study.FIRST[-1] or phase == "combo":
            stages["screen"] = metrics(list(train.values()), "screen", details if phase == "combo" else [])
        elif phase in ("confirm", "official"):
            stages[phase] = metrics(batch, phase, details)
    for stage in ("screen", "confirm", "official"):
        compare_summary(root / (stage + "-summary.json"), stages[stage])
    matched = {}
    for item in train.values():
        row, rec = item["row"], item["rec"]
        ds = row["dataset"]
        unit = 0 if row["official"] and ds == study.ARXIV else row["unit"]
        key = ds, row["official"], unit
        fingerprint = (rec["partitions"], rec["spectral_sha256"], rec["basis_vectors_sha256"], rec["edges_sha256"])
        require(matched.setdefault(key, fingerprint) == fingerprint, f"Training graph or partition differs in {row['name']}")
    decision = dict(training_count=len(train), replay_count=manifests["replay"]["jobs"], manifests=manifests,
                    lock_sha256=file_hash(root / "test-lock.json"), stages=stages, controls=mechanism_controls(train, details),
                    locked_winner={ds: next(iter(stages["test"][ds]), None) for ds in study.UNITS})
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "training.csv", [i["row"] for i in train.values()])
    write_csv(out / "paired.csv", details)
    write_json(out / "decision.json", decision)
    (out / "summary.md").write_text(render(decision), encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("training_count", "replay_count", "locked_winner")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("delivery"))
    args = parser.parse_args()
    run(args.root, args.out)
