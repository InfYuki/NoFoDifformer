"""Dispatch and verify the prespecified directional propagation comparison on ogbn-arxiv."""

import argparse
import math
from pathlib import Path
from statistics import mean

from large_graph_opt.round4.study import IDENTITY, check, digest, emit, hash_value, read, valid_count
from large_graph_opt.round5.study import summary


DS = "ogbn-arxiv"
MODULE = "large_graph_opt.round5.dir_run"
STAGES = ("dir_screen", "dir_confirm", "dir_official", "dir_test")
CONTROLS = ("default", "shuffled", "identity")
DIRECTIONS = ("real", *CONTROLS)


def plan(phase):
    official = phase == "dir_official"
    jobs = []
    for d in (("real", "default") if official else DIRECTIONS):
        for u in range(3 if official else 2):
            seed = 42 + u if official else (52 if phase == "dir_screen" else 552)
            jobs.append(dict(name=f"{DS}-{d}-u{u}-s{seed}", dataset=DS, unit=u, seed=seed, direction=d,
                             recipe="default", variant=d, arm="quadratic", preset="default", module=MODULE,
                             args=["--direction", d] + (["--official"] if official else [])))
    return jobs


def training_rows(root, phase, jobs):
    rows = {}
    for j in jobs:
        name, d, u = j["name"], j["direction"], j["unit"]
        official = phase == "dir_official"
        folder = root / "results" / phase / name
        source = folder / ("official_validation.json" if official else "development.json")
        r = read(source)
        tr, graph = r["training"], r["direction_graph"]
        check("test" not in r and all(r[k] == j[k] for k in (*IDENTITY, "recipe", "direction")),
              f"Run identity differs: {name}")
        check(r["model"] == tr["model"] and r["direction_graph"] == tr["direction_graph"]
              and r["model"]["augment"] == d and r["split"] == 0, f"Model metadata differs: {name}")
        check(all(r["model"].get(k) == v for k, v in dict(architecture="band_residual", nlayer=3,
              hidden_dim=128, k=3, num_freq=8, num_layers=1, nheads=2, Omega=50.).items()),
              f"Incorrect spectral backbone: {name}")
        for field in ("effective_edges_sha256", "skew_operator_sha256"):
            check(hash_value(graph[field]) if d in ("real", "shuffled") else graph[field] is None,
                  f"Unexpected direction operator {field}: {name}")
        check(graph["shuffle_seed"] == (20261210 if d == "shuffled" else None)
              and (d != "real" or graph["effective_edges_sha256"] == graph["input_edges_sha256"]),
              f"Direction construction differs: {name}")
        check(graph["total_propagation_steps_per_forward"] == (9 if d in ("real", "shuffled") else 6),
              f"Incorrect propagation cost: {name}")
        parts = r["partitions"]
        check(parts == tr["partitions"] and set(parts) == ({"train", "early"} if official else {"train", "early", "dev"})
              and all(hash_value(p["sha256"]) and p["nodes"] > 0 for p in parts.values()), f"Partitions differ: {name}")
        for metric, part in (("score", "early" if official else "dev"), ("selection", "early")):
            check(valid_count(r[metric]) and r[metric]["total"] == parts[part]["nodes"], f"Invalid count: {name}")
        check(not official or r["score"] == r["selection"], f"Official validation records differ: {name}")
        check(r["parameters"] > 0 and tr["lr"] == .005 and tr["decay"] == .0005 and tr["patience"] == 100
              and tr["budget"] == (1000 if official else 700) and 0 < tr["best_epoch"] <= tr["epochs"] <= tr["budget"]
              and math.isfinite(tr["seconds"]) and tr["seconds"] > 0, f"Training budget or time differs: {name}")
        check(all(hash_value(r[k]) for k in ("checkpoint_sha256", "edges_sha256", "spectral_sha256"))
              and r["checkpoint_sha256"] == digest(folder / "checkpoint.pt"), f"Invalid checkpoint: {name}")
        rows[(d,u)] = dict(r, name=name, report_sha256=digest(source), source=phase)
    return rows


def paired(rows, control, field="score"):
    pairs = []
    for d, u in sorted(rows):
        if d != "real":
            continue
        r, c = rows[(d,u)], rows[(control,u)]
        check(all(r[k] == c[k] for k in ("dataset", "seed", "split", "partitions", "edges_sha256",
                                          "spectral_sha256", "precision")), f"Unmatched {control} u{u}")
        if control != "default":
            check(r["parameters"] == c["parameters"], f"Control capacity differs: {control}")
        if control == "shuffled":
            check(r["direction_graph"]["skew_operator_sha256"] != c["direction_graph"]["skew_operator_sha256"],
                  "Shuffled and true operators are identical")
        a, b = r[field], c[field]
        n = a["total"]
        check(valid_count(a) and valid_count(b) and n == b["total"], "Inconsistent scoring counts")
        pairs.append(dict(unit=u, seed=r["seed"], total=n, correct=a["correct"], reference_correct=b["correct"],
                          delta_pp=100*(a["correct"]-b["correct"])/n, seconds=r["training"]["seconds"],
                          reference_seconds=c["training"]["seconds"]))
    return summary(pairs)


def provenance(root, rows, jobs):
    code = Path(__file__).resolve().parents[2]
    names = ("large_graph_opt/round5/direction_study.py", "large_graph_opt/round5/dir_run.py",
             "large_graph_opt/round5/directed.py",
             "large_graph_opt/round5/run.py", "large_graph_opt/round5/study.py",
             "large_graph_opt/round4/study.py", "large_graph_opt/round3/run.py", "large_graph_opt/round3/operators.py",
             "large_graph_opt/round2/splits.py", "large_graph_opt/features.py",
             "models/model_DTGFKAN.py", "models/nofo_multiscale.py", "scripts/train.py")
    sources = {}
    for name in names:
        path = next((base / name for base in (code, code/"src") if (base / name).is_file()), None)
        if path is not None:
            sources[path.relative_to(code).as_posix()] = digest(path)
    cache = root / "data" / "nofo_cache" / DS
    data = {f"nofo_cache/{DS}/{name}": digest(cache / name) for name in ("graph.pt", "splits.npz", "metadata.json")
            if (cache/name).is_file()}
    entries = []
    for j in jobs:
        r = rows[(j["direction"],j["unit"])]
        entries.append(dict(**{k: r[k] for k in (*IDENTITY, "recipe", "direction", "model", "direction_graph",
                                                  "partitions", "parameters", "edges_sha256", "spectral_sha256",
                                                  "checkpoint_sha256", "name", "source")},
                            variant=j["direction"], args=j["args"], module=MODULE, best_epoch=r["training"]["best_epoch"],
                            validation_correct=r["score"]["correct"], validation_total=r["score"]["total"],
                            validation_sha256=r["report_sha256"]))
    return dict(protocol="round5_direction", source_sha256=sources, cached_data_sha256=data, checkpoints=entries)


def load_test(root, rows, jobs, lock_path, lock):
    check(read(lock_path) == lock, "Official evidence no longer matches the test lock")
    for j in jobs:
        r = rows[j["direction"], j["unit"]]
        path = root / "results" / "dir_official" / j["name"] / "official_test.json"
        t = read(path)
        check(all(r[k] == t[k] for k in (*IDENTITY, "recipe", "direction", "checkpoint_sha256"))
              and valid_count(t["valid"]) and valid_count(t["test"])
              and all(t["valid"][k] == r["score"][k] for k in ("correct", "total")),
              f"Locked validation replay differs: {j['name']}")
        check(t["lock_sha256"] == digest(lock_path), "Different replay lock")
        r.update(test=t["test"], test_sha256=digest(path))


def evidence(rows):
    return [dict(**{k:r[k] for k in ("name","unit","seed","direction","checkpoint_sha256","report_sha256",
                                      "partitions","edges_sha256","spectral_sha256","direction_graph","parameters")},
                 correct=r["score"]["correct"], total=r["score"]["total"], best_epoch=r["training"]["best_epoch"],
                 epochs=r["training"]["epochs"], seconds=r["training"]["seconds"],
                 resources=r["training"].get("resources"), test_sha256=r.get("test_sha256")) for r in rows.values()]


def report(path, stages):
    lines = ["# ogbn-arxiv 引用方向传播", "",
             "真实方向臂在每个图块加入逐通道加权的引用方向差异。各臂共享二次图传播、低频谱基和可训练的非谐波读出。"
             "默认臂沿用原算子，置换臂固定随机翻转单向边，等参臂用隐藏状态替代方向差异。", "",
             "| 阶段 | 对照 | 真实方向准确率 % | 对照准确率 % | 配对增量 ± SD（百分点） | 改善数 | 训练耗时比 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s in stages:
        for ref, m in s["metrics"].items():
            lines.append(f"| {s['phase']} | {ref} | {m['accuracy_pct']:.3f} | {m['reference_pct']:.3f} | "
                         f"{m['mean_pp']:+.3f} ± {m['paired_sd_pp']:.3f} | {m['positive']}/{m['n']} | {m['time_ratio']:.2f} |")
    lines.extend(["", "种子 52 和 552 各须在两个时间窗口平均优于全部三个对照；两种子相对默认臂的平均增量须达到 "
                  "+0.20 个百分点。官方验证要求平均增量达到 +0.20 个百分点，并在三个种子中至少两个有所改善。"])
    for s in stages:
        lines.append("")
        if s["phase"] == "dir_test" and s["runs"]:
            lines.append(f"已重放 {s['runs']} 份锁定权重，验证命中与分母逐份吻合。")
        elif s["runs"]:
            lines.append(f"{s['phase']} 完成 {s['runs']} 次训练，{'通过' if s['passed'] else '未通过'}本阶段门槛。")
        else:
            lines.append(f"{s['phase']} 未启动，前一阶段未晋级。")
        if "pooled_default_pp" in s:
            lines.append(f"两个开发种子相对默认臂的平均增量为 {s['pooled_default_pp']:+.3f} 个百分点。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def decide(args):
    root = args.root.resolve()
    lock_path = args.lock_out or root / "dir-lock.json"
    passed, stages, prior, official = True, [], {}, {}
    for phase in STAGES:
        if phase == "dir_test":
            official_jobs = plan("dir_official") if passed else []
            jobs = [dict(j, source="dir_official", args=[*j["args"], "--replay", "--test", "--lock", str(lock_path.resolve())])
                    for j in official_jobs]
            lock = provenance(root, official, official_jobs) if passed else None
        else:
            jobs = plan(phase) if passed else []
        if args.phase == phase and args.command == "manifest":
            if phase == "dir_test" and jobs:
                emit(lock_path, lock)
            emit(args.out, jobs)
            return
        metrics, pooled = {}, None
        if phase == "dir_test":
            if jobs:
                load_test(root, official, jobs, lock_path, lock)
                metrics = {"default": paired(official, "default", "test")}
            rows = official if jobs else {}
        else:
            rows = training_rows(root, phase, jobs)
            if phase == "dir_official":
                official = rows
            if jobs:
                metrics = {c: paired(rows, c) for c in (("default",) if phase == "dir_official" else CONTROLS)}
            if phase == "dir_confirm" and jobs:
                for key, row in rows.items():
                    check(all(row[k] == prior[key][k] for k in ("partitions", "edges_sha256", "spectral_sha256",
                              "model", "direction_graph", "parameters")), f"Different replication inputs: {key}")
                pooled = mean([stages[0]["metrics"]["default"]["mean_pp"], metrics["default"]["mean_pp"]])
            if phase == "dir_screen":
                prior = rows
            passed = bool(jobs) and all(m["mean_pp"] > 0 for m in metrics.values())
            if phase == "dir_confirm":
                passed = passed and pooled >= .20
            elif phase == "dir_official":
                passed = passed and metrics["default"]["mean_pp"] >= .20 and metrics["default"]["positive"] >= 2
        stage = dict(phase=phase, runs=len(jobs), passed=passed, metrics=metrics)
        if pooled is not None:
            stage["pooled_default_pp"] = pooled
        if phase == "dir_test" and jobs:
            stage["lock_sha256"] = digest(lock_path)
        stages.append(stage)
        if args.phase == phase:
            emit(args.out, dict(**stage, records=evidence(rows)))
            if args.report or phase == "dir_test":
                report(args.report or root/"direction-report.md", stages)
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest","summarize"))
    parser.add_argument("phase", choices=STAGES)
    parser.add_argument("--root", type=Path, default=Path("."), help="Stage with results/ and data/")
    parser.add_argument("--out", type=Path, help="JSON output (stdout by default)")
    parser.add_argument("--lock-out", type=Path, help="Test lock (stage/dir-lock.json by default)")
    parser.add_argument("--report", type=Path, help="Markdown report path; enabled by default for final summary")
    decide(parser.parse_args())


if __name__ == "__main__":
    main()
