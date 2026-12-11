"""Audit the completed Round 4 run and export a portable Chinese report."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev


ROMAN, ARXIV = "roman-empire", "ogbn-arxiv"
DATASETS = (ROMAN, ARXIV)
PHASES = ("regular", "screen", "mixed", "extras", "combo", "confirm", "extra_confirm",
          "official", "extra_official")
OFFICIAL = ("official", "extra_official")
STAGES = {
    "主协议初筛": ("regular", "screen", "mixed"), "补充初筛": ("extras", "combo"),
    "主协议复验": ("confirm",), "补充复验": ("extra_confirm",), "官方验证": OFFICIAL,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else ["dataset"]
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)


def copy(root, evidence, path):
    target = evidence / path.relative_to(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != target.resolve():
        copyfile(path, target)


def score(value, context):
    n, k = value["total"], value["correct"]
    require(type(n) is int and type(k) is int and 0 <= k <= n and n > 0
            and math.isclose(k / n, value["accuracy"], abs_tol=1e-7), f"Invalid counts in {context}")
    return k, n


def identity(job):
    d, u, s, name = (job[k] for k in ("dataset", "unit", "seed", "name"))
    prefix, suffix = d + "-", f"-u{u}-s{s}"
    require(d in DATASETS and name.startswith(prefix) and name.endswith(suffix) and Path(name).name == name,
            f"Malformed job name {name}")
    v = name[len(prefix):-len(suffix)]
    require(v and job.get("variant", v) == v, f"Variant mismatch in {name}")
    return d, v, u, s


def verify_run(root, p, j):
    d, v, u, s = identity(j)
    official = p in OFFICIAL
    directory = root / "results" / p / j["name"]
    valpath = directory / ("official_validation.json" if official else "development.json")
    rec = load(valpath)
    for key in ("dataset", "unit", "seed", "arm", "preset"):
        require(rec[key] == j.get(key, "default"), f"Identity mismatch at {valpath}: {key}")
    require(rec.get("test") is None, f"Test field in validation at {valpath}")
    partitions = rec["partitions"]
    require(set(partitions) == ({"train", "early"} if official else {"train", "early", "dev"}),
            f"Invalid partitions in {valpath}")
    for k, part in (("selection", "early"), ("score", "early" if official else "dev")):
        require(score(rec[k], valpath)[1] == partitions[part]["nodes"], f"Scoring mask mismatch at {valpath}")
    weights = directory / "checkpoint.pt"
    sha = digest(weights)
    require(sha == rec["checkpoint_sha256"], f"Checkpoint SHA-256 differs at {weights}")
    tr = rec["training"]
    require(tr["model"] == rec["model"] and tr["partitions"] == partitions
            and 0 < tr["best_epoch"] <= tr["epochs"] <= tr["budget"]
            and math.isfinite(tr["seconds"]) and tr["seconds"] > 0, f"Training metadata mismatch at {valpath}")
    res = tr.get("resources", {})
    row = dict(phase=p, dataset=d, variant=v, unit=u, seed=s, name=j["name"], arm=rec["arm"],
               preset=rec["preset"], module=j.get("module", "large_graph_opt.round4.run"),
               args=json.dumps(j.get("args", [])), official=official, parameters=rec["parameters"],
               best_epoch=tr["best_epoch"], epochs=tr["epochs"], budget=tr["budget"], patience=tr["patience"],
               lr=tr["lr"], decay=tr["decay"], precision=rec.get("precision"), seconds=tr["seconds"],
               **{k: res.get(k) for k in ("total_seconds", "forward_backward_seconds", "peak_allocated_bytes",
                                     "peak_reserved_bytes", "propagation_steps_per_forward")})
    for k in ("selection", "score"):
        row.update({f"{k}_{field}": rec[k].get(field) for field in ("correct", "total", "accuracy", "ce", "macro_recall")})
    for k, part in partitions.items():
        row[f"{k}_nodes"], row[f"{k}_sha256"] = part["nodes"], part["sha256"]
    row.update(checkpoint_sha256=sha, validation_sha256=digest(valpath), edges_sha256=rec["edges_sha256"],
               spectral_sha256=rec["spectral_sha256"], validation_file=valpath.relative_to(root).as_posix())
    row["input_extra_width"] = (rec.get("extra_features") or {"shape": [0, 0]})["shape"][1]
    return dict(row=row, rec=rec, job=j, valpath=valpath)


def same_pair(a, b):
    fields = ("dataset", "unit", "seed", "partitions", "edges_sha256")
    require(all(a["rec"][k] == b["rec"][k] for k in fields), f"Unpaired masks: {a['job']['name']}")


def pairs(rows, baseline, metric="score"):
    result = []
    for item in sorted(rows, key=lambda x: (x["row"]["unit"], x["row"]["seed"])):
        r = item["row"]
        base = baseline[(r["dataset"], r["unit"], r["seed"])]
        same_pair(item, base)
        a, b = item["rec"][metric], base["rec"][metric]
        ka, total = score(a, item["job"]["name"])
        kb, total_b = score(b, base["job"]["name"])
        require(total == total_b, f"Paired denominators differ for {item['job']['name']}")
        delta = 100 * (ka - kb) / total
        buckets = []
        for key, group in a.get("degree_buckets", {}).items():
            other = b["degree_buckets"][key]
            require(group["total"] == other["total"], f"Unpaired degree bucket {key}")
            if group["total"]:
                buckets.append((100 * (group["correct"] - other["correct"]) / group["total"], key))
        worst = min(buckets, default=(None, None))
        source = r["validation_file"]
        ref_source = base["row"]["validation_file"]
        if metric == "test":
            source = str(Path(source).with_name("official_test.json").as_posix())
            ref_source = str(Path(ref_source).with_name("official_test.json").as_posix())
        result.append(dict(dataset=r["dataset"], variant=r["variant"], reference=base["row"]["variant"],
                           unit=r["unit"], seed=r["seed"], candidate_correct=ka, reference_correct=kb, total=total,
                           delta_pp=delta, seconds=r["seconds"], reference_seconds=base["row"]["seconds"],
                           candidate_ce=a.get("ce"), reference_ce=b.get("ce"), worst_degree_bucket=worst[1],
                           worst_degree_delta_pp=worst[0], source=source, reference_source=ref_source))
    return result


def summary(ps):
    units = defaultdict(list)
    for p in ps:
        units[p["unit"]].append(p["delta_pp"])
    diffs = [p["delta_pp"] for p in ps]
    acc = [100 * p["candidate_correct"] / p["total"] for p in ps]
    return dict(mean_pp=mean(mean(group) for group in units.values()), paired_sd=stdev(diffs) if len(ps)>1 else None,
                mean_accuracy=mean(acc), sd_accuracy=stdev(acc) if len(ps)>1 else None,
                positive=sum(d > 0 for d in diffs), worst_pp=min(diffs), n=len(ps),
                time_ratio=sum(p["seconds"] for p in ps)/sum(p["reference_seconds"] for p in ps))


def baselines(items):
    return {(i["row"]["dataset"], i["row"]["unit"], i["row"]["seed"]): i
            for i in items if i["row"]["variant"] == "default"}


def groups(items):
    out = defaultdict(list)
    for item in items:
        out[(item["row"]["dataset"], item["row"]["variant"])].append(item)
    return out


def gather(root, evidence):
    all_runs, manifests = {}, {}
    for p in (*PHASES, "combined_replay"):
        path = root / (p + ".json")
        jobs = load(path)
        manifests[p] = jobs
        copy(root, evidence, path)
        require(len({j["name"] for j in jobs}) == len(jobs), f"Duplicate job in {p}")
        if p == "combined_replay":
            continue
        for job in jobs:
            run = verify_run(root, p, job)
            all_runs[(p, job["name"])] = run
            copy(root, evidence, run["valpath"])
    return all_runs, manifests


def audit_replay(root, evidence, all_runs, manifests):
    lock_path, decision_path = root / "combined-lock.json", root / "combined-validation.json"
    lock, decision = load(lock_path)["checkpoints"], load(decision_path)
    copy(root, evidence, lock_path)
    copy(root, evidence, decision_path)
    by_key = {}
    for row in lock:
        key = tuple(row[k] for k in ("source", "dataset", "variant", "unit", "seed"))
        require(key not in by_key, f"Duplicate lock entry {key}")
        by_key[key] = row
    expected = set()
    off = [i for (p, _), i in all_runs.items() if p in OFFICIAL]
    official, baseline = groups(off), baselines(off)
    for d in DATASETS:
        expected_units = set(range(10 if d == ROMAN else 3))
        scored = {}
        computed_passes = []
        for (ds, v), items in official.items():
            if ds != d:
                continue
            require({i["row"]["unit"] for i in items} == expected_units and len(items) == len(expected_units)
                    and all(i["row"]["seed"] == 42+i["row"]["unit"] for i in items), f"Incomplete official {d}/{v}")
            if v == "default":
                continue
            m = summary(pairs(items, baseline))
            ref = decision[d]["all"][v]
            require(math.isclose(m["mean_pp"], ref["mean_pp"], abs_tol=1e-10)
                    and ref["improved"] == m["positive"], f"Official decision mismatch {d}/{v}")
            scored[v] = m["mean_pp"]
            if m["mean_pp"] >= .20 and m["positive"] >= (7 if d == ROMAN else 2):
                computed_passes.append(v)
        computed_passes.sort(key=lambda v: (-scored[v], official[(d,v)][0]["row"]["phase"] != "official", v))
        require(decision[d].get("passed", []) == computed_passes and decision[d]["winner"] ==
                (computed_passes[0] if computed_passes else None), f"Winner does not follow official validation {d}")
        for v in (["default", *computed_passes] if computed_passes else []):
            for item in official[(d, v)]:
                row = item["row"]
                expected.add((row["phase"], d, v, row["unit"], row["seed"]))
    require(set(by_key) == expected, "Lock membership differs from official gates")
    audited = []
    for job in manifests["combined_replay"]:
        d, v, u, s = identity(job)
        source = job["source"]
        k = (source, d, v, u, s)
        require(k in by_key, f"Unchecked or duplicate replay {k}")
        entry = by_key.pop(k)
        item = all_runs[(source, job["name"])]
        r, rec = item["row"], item["rec"]
        for key in ("dataset", "unit", "seed", "arm", "preset", "model", "parameters", "partitions",
                    "edges_sha256", "spectral_sha256", "checkpoint_sha256"):
            require(entry[key] == rec[key], f"Lock field mismatch {k}/{key}")
        require(entry["official_validation"] == rec["score"]["correct"] and entry["best_epoch"] == r["best_epoch"],
                f"Invalid validation count or epoch in lock {k}")
        flags = job["args"]
        require("--replay" in flags and "--test" in flags and flags[flags.index("--lock")+1] == "combined-lock.json",
                f"Missing combined lock in replay command {k}")
        tpath = item["valpath"].with_name("official_test.json")
        t = load(tpath)
        require(all(t[field] == rec[field] for field in ("dataset", "unit", "seed", "arm", "preset","checkpoint_sha256"))
                and score(t["valid"], tpath) == score(rec["score"], tpath), f"Frozen validation mismatch {k}")
        score(t["test"], tpath)
        rec["test"] = t["test"]
        r.update(test_correct=t["test"]["correct"], test_total=t["test"]["total"], test_accuracy=t["test"]["accuracy"],
                 test_sha256=digest(tpath))
        copy(root, evidence, tpath)
        audited.append(dict(dataset=d, variant=v, unit=u, seed=s, source=source, checkpoint_sha256=r["checkpoint_sha256"],
                            validation_correct=t["valid"]["correct"], validation_total=t["valid"]["total"],
                            test_correct=r["test_correct"], test_total=r["test_total"],
                            validation_sha256=r["validation_sha256"], test_sha256=r["test_sha256"]))
    require(not by_key, f"Locked checkpoints missing from replay: {list(by_key)}")
    seen = {path.resolve() for p in OFFICIAL for path in (root/"results"/p).glob("*/official_test.json")}
    expected_paths = {i["valpath"].with_name("official_test.json").resolve() for i in off if "test" in i["rec"]}
    require(seen == expected_paths, "Unexpected official test record outside the combined lock")
    write_json(evidence/"replay_audit.json", dict(lock_sha256=digest(lock_path), checkpoints=audited))
    return decision, audited


def exits(root, evidence, all_runs, manifests):
    logs = []
    for path in sorted((root/"logs").glob("*/*.exit.json")):
        phase, name = path.parent.name, path.name[:-len(".exit.json")]
        record = load(path)
        if phase not in manifests:
            manifest = root/(phase+".json")
            if not manifest.is_file():
                continue
            extra = load(manifest)
            if not isinstance(extra, list) or not all(isinstance(j,dict) and "name" in j for j in extra):
                continue
            manifests[phase] = extra
            copy(root, evidence, manifest)
        job = next((j for j in manifests[phase] if j["name"] == name), None)
        if job is None:
            continue
        source = job.get("source", phase)
        if (source, name) not in all_runs:
            continue
        is_replay = "--replay" in job.get("args", [])
        logs.append(dict(phase=phase, source=source, name=name, device=record.get("device"), code=record["code"],
                         replay=is_replay, path=path.relative_to(root).as_posix()))
        copy(root, evidence, path)
    by_run = defaultdict(list)
    for x in logs:
        by_run[(x["source"], x["name"], x["replay"])].append(x)
    for (phase, name), item in all_runs.items():
        for replay, prefix in [(False,"train"), (True,"replay")]:
            items = by_run[(phase, name, replay)]
            codes = [x["code"] for x in items]
            if codes:
                require(0 in codes, f"Exit log has no successful attempt: {name}/{prefix}")
            item["row"][prefix+"_exit_codes"] = ",".join(map(str,codes))
            item["row"][prefix+"_devices"] = ",".join(str(x["device"]) for x in items)
    write_json(evidence/"exit_audit.json", logs)
    return logs


def collect_stages(all_runs):
    stage_data, detail = {}, []
    initial_b = baselines([i for (p,_),i in all_runs.items() if p == "regular"])
    for stage, phase_list in STAGES.items():
        items = [i for (p,_),i in all_runs.items() if p in phase_list]
        reference = initial_b if stage in ("主协议初筛","补充初筛") else baselines(items)
        stage_data[stage] = {}
        for (ds,variant), rows in groups(items).items():
            if variant == "default":
                continue
            ps = pairs(rows, reference)
            stage_data[stage][(ds,variant)] = (summary(ps), ps)
            detail.extend(dict(stage=stage, **p) for p in ps)
            if stage == "官方验证" and all("test" in i["rec"] for i in rows):
                detail.extend(dict(stage="锁定测试",**p) for p in pairs(rows,reference,"test"))
    all_screen = [i for (p,_),i in all_runs.items() if p in ("regular","screen","mixed")]
    by_v = groups(all_screen)
    direction = by_v.get((ARXIV,"dir_means"), [])
    ctrl = {(i["row"]["dataset"],i["row"]["unit"],i["row"]["seed"]): i
            for i in by_v.get((ARXIV,"undir_moments"), [])}
    if direction:
        ps = pairs(direction, ctrl)
        detail.extend(dict(stage="有向特征与同宽对照", **p) for p in ps)
    return stage_data, detail


def fmt(n, digits=3, sign=False):
    if n is None:
        return "—"
    return format(n, ("+" if sign else "")+f".{digits}f")


def pm(m, s, digits=2, sign=False):
    return f"{fmt(m,digits,sign)} ± {fmt(s,digits)}"


def table(lines, title, headers, rows):
    lines.extend(["", "## "+title, ""])
    if not rows:
        lines.append("本阶段无晋级作业。")
        return
    lines.extend(["| "+" | ".join(headers)+" |", "|"+"|".join(["---"]*len(headers))+"|"])
    lines.extend("| "+" | ".join(str(v) for v in row)+" |" for row in rows)


def short(ds):
    return "Roman" if ds == ROMAN else "arxiv"


def official_tables(lines, all_runs, decision):
    items = [i for (p,_),i in all_runs.items() if p in OFFICIAL]
    baseline = baselines(items)
    rows, details = [], []
    for (d,v), g in sorted(groups(items).items(), key=lambda k:(DATASETS.index(k[0][0]),k[0][1]!="default",k[0][1])):
        vals = pairs(g, baseline)
        m = summary(vals)
        tests = pairs(g, baseline, "test") if all("test" in i["rec"] for i in g) else []
        t = summary(tests) if tests else {}
        status = "配对参照" if v == "default" else ("验证首选" if decision[d]["winner"]==v else (
            "通过门槛" if v in decision[d].get("passed",[]) else "止于验证"))
        rows.append([short(d),v,status,pm(m["mean_accuracy"],m["sd_accuracy"]),
                     "参照" if v=="default" else pm(m["mean_pp"],m["paired_sd"],3,True),
                     pm(t["mean_accuracy"],t["sd_accuracy"]) if t else "未重放",
                     ("参照" if v=="default" else pm(t["mean_pp"],t["paired_sd"],3,True)) if t else "—",
                     f"{t['positive']}/{t['n']}" if t and v!="default" else "—"])
        if v != "default":
            for n,p in enumerate(vals):
                test = tests[n] if tests else {}
                details.append([short(d),v,p["unit"],p["seed"],
                                f"{p['candidate_correct']} / {p['reference_correct']} / {p['total']}",
                                fmt(p["delta_pp"],3,True),
                                f"{test['candidate_correct']} / {test['reference_correct']} / {test['total']}" if test else "未重放",
                                fmt(test.get("delta_pp"),3,True)])
    table(lines,"同轮官方验证和锁定测试",
          ["图","配置","验证决定","验证准确率 %","验证配对差 pp","测试准确率 %","测试配对差 pp","测试改善"],rows)
    lines.extend(["","Roman 的十个官方划分分别配种子 42–51。arxiv 的种子 42–44 共享同一官方时间划分。"
                  "均值后的数值为样本标准差。每个配对先在同一划分和种子内按命中数相减；测试成绩未参与验证排序。"])
    table(lines,"逐划分与种子的官方配对",
          ["图","候选","单位","种子","验证命中（候选 / 参照 / 分母）","Δ pp","测试命中（候选 / 参照 / 分母）","Δ pp"],details)
    return rows


def mechanism(lines, root, evidence, detail):
    rows = []
    for d in DATASETS:
        path = root/"diagnostics"/("coverage-"+d+".json")
        obs = load(path)
        require(obs["dataset"] == d and len(obs["layers"]) > 0 and len(obs["checkpoint_sha256"])==64,
                f"Invalid rank coverage evidence {path}")
        copy(root,evidence,path)
        basis = root/"data"/"round4_basis"/d/"diagnostics.json"
        if basis.is_file():
            br = load(basis)
            require(obs["mixed_sha256"] == br["mixed_sha256"] and obs["edges_sha256"] == br["edges_sha256"],
                    f"Coverage and basis provenance disagree for {d}")
            copy(root,evidence,basis)
        for layer in obs["layers"]:
            lv, mx = layer["low32"], layer["mixed32"]
            rows.append([short(d),obs["seed"],layer["layer"]+1,fmt(100*lv["retained_fraction"],2),
                         fmt(100*mx["retained_fraction"],2),fmt(100*lv["centered_retained_fraction"],2)
                         if lv["centered_retained_fraction"] is not None else "—",
                         fmt(100*mx["centered_retained_fraction"],2) if mx["centered_retained_fraction"] is not None else "—",
                         fmt(100*mx["halves"]["last16"]["retained_fraction"],2)
                         if mx["halves"]["last16"]["retained_fraction"] is not None else "—"])
    table(lines,"冻结模型中 32 个谱模态对隐藏表示的覆盖",
          ["图","种子","层","低频保留 %","混合保留 %","低频去均值后 %","混合去均值后 %","混合投影中高频占比 %"],rows)
    lines.extend(["","每图固定一个低频参照检查点，在原前向的同一层输入上分别计算最低 32 模态、最低 16 加最高 16 模态的投影能量。"
                  "前四个百分比以相应隐藏表示总能量为分母，末列以混合投影能量为分母。"
                  "该诊断衡量子空间覆盖；更换谱基后重新训练的分类增益见主协议初筛的 mixed 行。"
                  "共享的可学习非谐波频率、幅值读出和谱投影保留在所有可晋级配置的前向中。"
                  "节点局部特征、全图仿射或二次传播和读出也能改变分类结果，仅凭某个候选胜出不能辨认频率学习的独立贡献。"])
    ctrl = [p for p in detail if p["stage"]=="有向特征与同宽对照"]
    if ctrl:
        m = summary(ctrl)
        lines.extend(["",f"arxiv 单跳有向均值相对同宽无向均值和标准差，在两个内部窗口的配对平均差为 "
                      f"{pm(m['mean_pp'],m['paired_sd'],3,True)} pp，改善 {m['positive']}/{m['n']}。"
                      "该比较同时改变邻居的分组和聚合统计量。"])


def core_appendix(lines, root, evidence, audited):
    path = root/"diagnostics"/"core_audit.json"
    if not path.is_file():
        return
    payload = load(path)
    require(payload["lock_sha256"] == digest(root/"combined-lock.json")
            and payload["replay_manifest_sha256"] == digest(root/"combined_replay.json"),
            "Core diagnostics refer to another combined lock or replay manifest")
    locked = {(a["dataset"],a["variant"],a["unit"],a["seed"]):a for a in audited}
    observations = defaultdict(list)
    seen = set()
    for item in payload["results"]:
        key = tuple(item[k] for k in ("dataset","variant","unit","seed"))
        stored = locked[key]
        n = item["valid_nodes"]
        require(key not in seen and item["checkpoint_sha256"] == stored["checkpoint_sha256"]
                and (n,item["npu_correct"]) == (stored["validation_total"],stored["validation_correct"])
                and item["cpu_correct"]-item["npu_correct"] == item["cpu_minus_npu_correct"]
                and 0 <= item["cpu_correct"] <= n and 0 <= item["masked_cpu_correct"] <= n
                and item["wrong_to_correct"]-item["correct_to_wrong"] ==
                    item["masked_cpu_correct"]-item["cpu_correct"] == item["masked_minus_full_correct"]
                and math.isclose(item["masked_minus_full_pp"],100*item["masked_minus_full_correct"]/n,abs_tol=1e-10)
                and item["layers"],f"Invalid core diagnostics for {key}")
        seen.add(key)
        observations[key[:2]].append(item)
    require(set(observations)=={k[:2] for k in locked},"Core diagnostics omit a locked configuration")
    if payload["units"] == "all":
        require(seen == set(locked), "Core audit advertised all units but has missing rows")
    copy(root,evidence,path)
    rows = []
    for (d,v),items in sorted(observations.items()):
        layers = [l for i in items for l in i["layers"]]
        delta = [i["masked_minus_full_pp"] for i in items]
        cpu = [i["cpu_minus_npu_correct"] for i in items]
        frac = [l["gated_shared_l2"]/l["gated_total_spectral_l2"] for l in layers if l["gated_total_spectral_l2"]>0]
        rows.append([short(d),v,len(items),f"{min(cpu):+d} 至 {max(cpu):+d}",sum(i["changed_predictions"] for i in items),
                     fmt(mean(delta),3,True),fmt(mean(l["gate_mean"] for l in layers),3),
                     fmt(mean(frac) if frac else None,3)])
    if rows:
        table(lines,"附录　锁定模型的共享非谐波分支",
              ["图","配置","检查点数","CPU−NPU 原验证命中数范围","遮蔽后改变的预测数（合计）",
               "遮蔽−完整准确率 pp","谱门控均值","共享/总谱输出范数比"],rows)
    else:
        lines.extend(["","## 附录　锁定模型的共享非谐波分支","","没有进入联合锁的模型可供诊断。"])
    lines.extend(["","在锁定权重上用 CPU 重新执行原模型验证前向，记录各图块谱分支的门控系数。"
                  "随后把共享非谐波读出整体置零（含其常数响应），原权重的全图传播、注意力与分类头参与完整的第二次前向，门控随输入重新计算。"
                  "表中列出同一 CPU 权重在遮蔽前后的命中差。末列在未遮蔽前向中，先对每层验证行计算门控后的共享项 L2 范数与总谱项 L2 范数之比，再对有效层和检查点取算术平均。"
                  "该比值受向量叠加与抵消影响；预测变化衡量冻结模型对整个共享读出的依赖。判断可学习频率相对固定频率的贡献还需要单独的配对训练。"
                  "映射后的频率、谱响应取值范围、逐层范数和错对转换数见[核心诊断原始记录](evidence/diagnostics/core_audit.json)。"])


def readout_stats(metric, units, seeds):
    rows = metric["pairs"]
    require(sorted((p["unit"],p["seed"]) for p in rows)==sorted(zip(units,seeds)),
            "Missing or repeated frozen-readout pairing")
    adapted = []
    for p in rows:
        n, a, b = (p[k] for k in ("total","correct","reference_correct"))
        require(all(type(v) is int for v in (a,b,n)) and n>0 and 0<=a<=n and 0<=b<=n
                and math.isclose(p["delta_pp"],100*(a-b)/n,abs_tol=1e-10), "Invalid frozen-readout counts")
        adapted.append(dict(unit=p["unit"],candidate_correct=a,total=n,delta_pp=p["delta_pp"],seconds=1,reference_seconds=1))
    values = summary(adapted)
    require(math.isclose(values["mean_pp"],metric["mean_pp"],abs_tol=1e-10)
            and values["positive"]==metric["positive"],"Frozen-readout aggregate differs from counts")
    refs = [100*p["reference_correct"]/p["total"] for p in rows]
    values.update(reference_accuracy=mean(refs),reference_sd=stdev(refs) if len(rows)>1 else None)
    return values


def verify_readout_lock(folder,cfg,validation,test,runs,dataset):
    lock_file = folder/"lock.json"
    lock = load(lock_file)
    require(lock["passed"] and lock["config_sha256"]==digest(folder/"config.json") and
            all(lock["config"][k]==cfg[k] for k in ("k","alpha")),f"Independent configuration lock mismatch {dataset}")
    entries = {(e["unit"],e["seed"]):e for e in lock["checkpoints"]}
    by_key = {(r["unit"],r["seed"]):r for r in validation["pairs"]}
    require(len(lock["checkpoints"])==len(entries) and set(entries)==set(by_key),f"Incomplete independent lock {dataset}")
    for p in test["pairs"]:
        key = p["unit"],p["seed"]
        e, val = entries[key],by_key[key]
        original = [i for (phase,_),i in runs.items() if phase in OFFICIAL and
                    (i["row"]["dataset"],i["row"]["variant"],i["row"]["unit"],i["row"]["seed"])==(dataset,"default",*key)]
        require(len(original)==1 and e["checkpoint_sha256"]==original[0]["row"]["checkpoint_sha256"] and
                all(e[k]==val[k] for k in ("correct","reference_correct","total")),
                f"Independent lock differs from official source or validation {dataset}/{key}")
        vpath, tpath = ((folder/e[k]).resolve() for k in ("validation_file","test_file"))
        require(folder.resolve() in vpath.parents and folder.resolve() in tpath.parents and
                digest(vpath)==e["validation_sha256"],f"Invalid independent validation source for {dataset}/{key}")
        raw = load(tpath)
        require(raw["lock_sha256"]==digest(lock_file) and raw["checkpoint_sha256"]==e["checkpoint_sha256"]
                and raw["validation_sha256"]==e["validation_sha256"], f"Invalid independent replay provenance {dataset}/{key}")
        obs = raw["test"]
        require(len(obs["indices_sha256"])==64 and len(obs["candidates"])==1 and
                score(obs["baseline"],tpath)==(p["reference_correct"],p["total"]) and
                score(obs["candidates"][0],tpath)==(p["correct"],p["total"]),f"Independent replay counts differ {dataset}/{key}")


def readout_appendix(lines, root, evidence, runs):
    src = root/"independent"
    if not (src/"summary.json").is_file():
        return
    payload = load(src/"summary.json")
    records = payload["datasets"]
    require(payload["protocol"]=="frozen_model_unlabeled_diffusion" and set(records) <= set(DATASETS),
            "Unrecognized independent readout summary")
    pending = [d for d in DATASETS if d not in records or
               (records[d].get("dev_passed") and "official" not in records[d]) or
               (records[d].get("official_passed") and "test" not in records[d])]
    if pending:
        lines.extend(["",f"独立冻结读出分支仍有待完成的预登记阶段（{'、'.join(pending)}）；本次汇总仅含已完成的纯模型及诊断结果。"])
        return
    protocol = root/"large_graph_opt"/"round4"/"冻结读出协议.md"
    if not protocol.is_file():
        protocol = Path(__file__).parent/"冻结读出协议.md"
    require(protocol.is_file(),"Frozen readout protocol missing")
    dest = evidence/"independent"
    dest.mkdir(exist_ok=True,parents=True)
    copyfile(protocol,dest/protocol.name)
    portable = [p for p in sorted(src.rglob("*")) if p.is_file() and p.suffix.lower() in (".json",".md")]
    for p in portable:
        copy(root,evidence,p)
    separate = ["# 冻结 NoFoDifformer 的无标签邻域读出","",
                "在 CPU 上冻结每个单位的默认模型权重，分别比较原 logits 和邻域读出的命中数。"
                "后处理计算 Z + α(PᵏZ − Z)，P 为去自环、去重后无向邻接的行归一化，孤点保留自身。"
                "标签仅用于对候选打分和验证，无标签拓扑决定传播。Roman 使用 baseline，arxiv 使用 quadratic。"
                "本项独立登记，纯模型主协议继续使用各自的官方验证排序。"]
    screen_rows, phase_rows, official_pairs = [], [], []
    states = []
    for d in DATASETS:
        dev = payload["datasets"][d]
        units = list(range(3 if d==ROMAN else 2))
        study = dev["screen"]
        options = {(r["k"],r["alpha"]) for r in study}
        require(options == {(k,a) for k in (1,2) for a in (-.30,.20,.40)} and len(study)==6,
                f"Wrong development search for {d}")
        for r in study:
            m = readout_stats(r,units,[42]*len(units))
            screen_rows.append([short(d),r["k"],r["alpha"],fmt(m["mean_pp"],3,True),f"{m['positive']}/{m['n']}"])
        eligible = [r for r in study if r["mean_pp"]>0]
        selected = min(eligible,key=lambda r:(-r["mean_pp"],r["k"],abs(r["alpha"]),r["alpha"]),default=None)
        cfg = dev.get("selected")
        require((None if selected is None else (selected["k"],selected["alpha"]))==
                (None if cfg is None else (cfg["k"],cfg["alpha"])), f"Selection mismatch for {d}")
        confirm = dev.get("confirm")
        require((confirm is None)==(selected is None),f"Incomplete seed 242 readout confirmation {d}")
        con = None if confirm is None else readout_stats(confirm,units,[242]*len(units))
        accepted = con is not None and con["mean_pp"]>0 and (selected["mean_pp"]+con["mean_pp"])/2>=.20
        require(accepted==dev["dev_passed"],f"Development readout gate differs for {d}")
        code = "—" if cfg is None else f"k={cfg['k']}, α={cfg['alpha']}"
        if con:
            phase_rows.append([short(d),code,"开发复验 242",pm(con["reference_accuracy"],con["reference_sd"]),
                               pm(con["mean_accuracy"],con["sd_accuracy"]),pm(con["mean_pp"],con["paired_sd"],3,True),
                               f"{con['positive']}/{con['n']}"])
        off = dev.get("official")
        require((off is not None)==accepted,f"Incomplete independent official validation {d}")
        passes = False
        official_units = list(range(10 if d==ROMAN else 3))
        official_seeds = [42+i for i in official_units]
        if off is not None:
            m = readout_stats(off,official_units,official_seeds)
            passes = m["mean_pp"]>=.20 and m["positive"]>=(7 if d==ROMAN else 2)
            require(passes==dev.get("official_passed"),f"Official independent readout gate differs for {d}")
            phase_rows.append([short(d),code,"官方验证",pm(m["reference_accuracy"],m["reference_sd"]),
                               pm(m["mean_accuracy"],m["sd_accuracy"]),pm(m["mean_pp"],m["paired_sd"],3,True),
                               f"{m['positive']}/{m['n']}"])
        lock_path = src/d/"lock.json"
        test = dev.get("test")
        require(passes==lock_path.is_file() and (test is not None)==passes,
                f"Independent lock or frozen-test results do not match official gate for {d}")
        if test is not None:
            require(dev["lock_sha256"] == digest(lock_path),f"Summary and independent lock differ for {d}")
            verify_readout_lock(src/d,cfg,off,test,runs,d)
            m = readout_stats(test,official_units,official_seeds)
            phase_rows.append([short(d),code,"锁定测试",pm(m["reference_accuracy"],m["reference_sd"]),
                               pm(m["mean_accuracy"],m["sd_accuracy"]),pm(m["mean_pp"],m["paired_sd"],3,True),
                               f"{m['positive']}/{m['n']}"])
        state = ("已按独立锁报告测试" if passes else "止于官方验证，未读取测试" if accepted else
                 "止于开发复验，未读取测试" if cfg else "初筛无正增量，未读取测试")
        states.append([short(d),code,state])
        for phase,part in (("验证",off),("测试",test)):
            if part is None:
                continue
            for p in part["pairs"]:
                delta = p.get("cpu_source_delta_correct")
                if phase=="验证":
                    official_record = [i for (batch,_),i in runs.items() if batch in OFFICIAL and
                                       (i["row"]["dataset"],i["row"]["unit"],i["row"]["seed"],i["row"]["variant"])
                                       ==(d,p["unit"],p["seed"],"default")]
                    require(len(official_record)==1 and p["total"]==official_record[0]["rec"]["score"]["total"]
                            and p["source_correct"]==official_record[0]["rec"]["score"]["correct"]
                            and delta==p["reference_correct"]-p["source_correct"],
                            f"Independent CPU/NPU reference mismatch for {d}/u{p['unit']}")
                official_pairs.append([short(d),phase,p["unit"],p["seed"],p["reference_correct"],p["correct"],p["total"],
                                       fmt(p["delta_pp"],3,True),"—" if delta is None else delta])
    phase_cols = ["图","冻结配置","阶段","CPU 原模型 %","CPU 邻域读出 %","配对差 pp","改善数"]
    table(separate,"独立分支最终状态",["图","配置","测试状态"],states)
    table(separate,"六种设置的内部筛查",["图","k","α","种子 42 配对均值 pp","改善数"],screen_rows)
    if phase_rows:
        table(separate,"复验与官方结果",phase_cols,phase_rows)
    if official_pairs:
        table(separate,"官方逐权重配对",["图","阶段","单位","种子","CPU 原始命中","邻域命中","分母","Δ pp","CPU−NPU 原验证命中"],official_pairs)
    separate.extend(["",f"登记协议 SHA-256 为 `{digest(protocol)}`。各阶段均值后为样本标准差。"
                     "训练设备与 CPU 的数值差单列，各项增量均在相同 CPU 前向、同权重、同节点之间计算。"
                     "原始文件包括[结果汇总](summary.json)与[登记协议](冻结读出协议.md)。"])
    result = dest/"冻结读出结果.md"
    result.write_text("\n".join(separate)+"\n",encoding="utf-8")
    paths = [dest/protocol.name,result,*[dest/p.relative_to(src) for p in portable]]
    write_json(dest/"evidence_sha256.json",{p.relative_to(dest).as_posix():digest(p) for p in paths})
    table(lines,"附录　冻结模型的 CPU 邻域读出",["图","配置","是否可报告独立测试"],states)
    off_rows = [row for row in phase_rows if row[2] in ("官方验证","锁定测试")]
    if off_rows:
        table(lines,"冻结读出的同权重官方结果",phase_cols,off_rows)
    lines.extend(["","该独立读出使用无向图的无标签拓扑传播 logits，参照和候选均取自同一 CPU 前向的冻结基线。"
                  "测试仅用于达到独立官方门槛并写入逐权重锁的图。"
                  "完整六臂初筛、独立种子复验、CPU 与 NPU 原验证命中差和锁定路径见[冻结读出记录](evidence/independent/冻结读出结果.md)。"])


def run(root, out):
    root, out = root.resolve(), out.resolve()
    require(root != out and (root/"results") not in (out,*out.parents), "Choose a separate export directory")
    evidence = out/"evidence"
    evidence.mkdir(exist_ok=True, parents=True)
    items, manifests = gather(root,evidence)
    decision, audited = audit_replay(root,evidence,items,manifests)
    logs = exits(root,evidence,items,manifests)
    for name in ("协议.md","补充协议.md"):
        path = root/"large_graph_opt"/"round4"/name
        if not path.is_file():
            path = Path(__file__).parent/name
        if path.is_file():
            copyfile(path,evidence/name)
    for path in sorted(root.glob("*.json")):
        if (path.name.startswith(("regular","screen","mixed","confirm","official","extras","extra_","combo","combined"))
                and path.name not in {p+".json" for p in manifests} and path.stat().st_size <= 20*(1<<20)):
            copy(root,evidence,path)
    stats, detail = collect_stages(items)
    rows = [i["row"] for i in items.values()]
    write_csv(out/"training_summary.csv",rows)
    write_csv(evidence/"paired_details.csv",detail)
    lines = ["# NoFoDifformer 第四轮大图实验结果",""]
    official_items = [i for (p,_),i in items.items() if p in OFFICIAL]
    og = groups(official_items)
    for d in DATASETS:
        winner = decision[d]["winner"]
        if winner:
            tr = summary(pairs(og[(d,winner)], baselines(official_items), "test"))
            lines.append(f"**{d}** 按官方验证选定 `{winner}`。锁定测试准确率为 "
                         f"**{pm(tr['mean_accuracy'],tr['sd_accuracy'])}%**，相对同轮强参照的配对差为 "
                         f"**{pm(tr['mean_pp'],tr['paired_sd'],3,True)} 个百分点**，{tr['positive']}/{tr['n']} 个配对改善。")
        else:
            lines.append(f"**{d}** 本轮没有通过官方验证门槛的配置，未触发该图的正式测试。")
        lines.append("")
    lines.append(f"共核实 {len(rows)} 次正式训练及其检查点、{len(audited)} 份锁后测试记录。"
                 "Roman 的同轮参照是完整仿射传播的非谐波基线，arxiv 的同轮参照增加精确二次传播。"
                 "历史锁定测试分别为 Roman 88.05 ± 0.52%、arxiv 二次传播 72.81 ± 0.34%；本报告所有增量都用第四轮相应训练批的配对结果计算。")
    official_tables(lines,items,decision)
    lines.extend(["","## 从开发到锁定的比较规则","",
                  "开发阶段仅使用官方训练节点。Roman 的三个分层重划分及 arxiv 的两个滚动时间窗各自区分拟合、选轮、打分集。"
                  "首次达到最高选轮准确率即保存检查点，选轮交叉熵控制早停。初筛模型种子为 42，主协议前两名换 242 复验。"
                  "补充协议在首批 20 次训练后登记，以 342 重训补充候选、同轮强基线及可用的主协议胜者。"
                  "同一图的候选共享训练预算。开发确认要求新种子差值为正且两种子等权均值至少 +0.20 pp；补充候选还须在 342 上超过主协议候选。"
                  "官方验证要求同轮配对差至少 +0.20 pp，且 Roman 至少 7/10、arxiv 至少 2/3 改善。"
                  "通过的候选及同轮参照均锁定并各重放一次。"])
    protocols = [(label,f"evidence/{name}") for name,label in (("协议.md","主协议"),("补充协议.md","补充协议"))
                 if (evidence/name).is_file()]
    if protocols:
        lines.extend(["","各配置的单因素定义、预算与停止规则见 "+"、".join(f"[{l}]({p})" for l,p in protocols)+"。"])
    for stage, records in stats.items():
        if stage == "官方验证":
            continue
        data_rows = []
        for (d,v),(m,_) in sorted(records.items(),key=lambda x:(DATASETS.index(x[0][0]),-x[1][0]["mean_pp"])):
            data_rows.append([short(d),v,pm(m["mean_pp"],m["paired_sd"],3,True),f"{m['positive']}/{m['n']}",
                              fmt(m["worst_pp"],3,True),fmt(m["time_ratio"],2)])
        table(lines,stage,["图","候选","配对均值 ± SD（pp）","改善","最差 pp","训练耗时倍数"],data_rows)
    repeated = []
    screened = {**stats["主协议初筛"],**stats["补充初筛"]}
    finals = {(i["row"]["dataset"],i["row"]["variant"]) for i in official_items}
    for stage, seed in (("主协议复验",242),("补充复验",342)):
        for (d,v),(novel,_) in stats[stage].items():
            initial = screened[(d,v)][0]
            combined = (initial["mean_pp"]+novel["mean_pp"])/2
            repeated.append([short(d),v,seed,fmt(initial["mean_pp"],3,True),fmt(novel["mean_pp"],3,True),
                             fmt(combined,3,True),"是" if (d,v) in finals else "否"])
    table(lines,"更换初始化后能否复现",
          ["图","配置","复验种子","42 Δ pp","复验 Δ pp","两种子平均 Δ pp","进入任一官方批次"],repeated)
    lines.extend(["","同一图内对开发单位等权。主协议和补充协议分别采用各自的新种子；"
                  "同一候选也可能作为补充协议的强参照在 342 重训。末列汇总实际官方训练名单。"])
    table(lines,"各批训练资源",["批次","作业数","合计设备训练小时","单作业最大分配 GiB","单作业最大保留 GiB"],[
        [p,len(rs),fmt(sum(r["seconds"] for r in rs)/3600,2),
         fmt(max((r["peak_allocated_bytes"] for r in rs if r["peak_allocated_bytes"] is not None),default=0)/2**30,2)
         if any(r["peak_allocated_bytes"] is not None for r in rs) else "—",
         fmt(max((r["peak_reserved_bytes"] for r in rs if r["peak_reserved_bytes"] is not None),default=0)/2**30,2)
         if any(r["peak_reserved_bytes"] is not None for r in rs) else "—"]
        for p in PHASES for rs in [[r for r in rows if r["phase"]==p]] if rs])
    big = sorted([p for p in detail if p["delta_pp"] < -1 and p["stage"] != "有向特征与同宽对照"],key=lambda p:p["delta_pp"])
    if big:
        table(lines,"退化超过 1 pp 的配对",["阶段","图","候选","单位/种子","总 Δ pp","最差度数组","组内 Δ pp"],[
            [p["stage"],short(p["dataset"]),p["variant"],f"{p['unit']}/{p['seed']}",fmt(p["delta_pp"],3,True),
             p["worst_degree_bucket"],fmt(p["worst_degree_delta_pp"],3,True)] for p in big[:12]])
        lines.extend(["",f"共有 {len(big)} 个开发、官方验证或锁后测试配对低于 −1 pp，表中按退化幅度最多列前 12 个。"
                      "度数组按从低到高编号。Roman 分界为 2、3；arxiv 分界为 2、5、12。"
                      "完整逐对命中数、交叉熵及最差度数组见 [配对明细](evidence/paired_details.csv)。"])
    else:
        lines.extend(["","各训练阶段均无相对同轮强参照退化超过 1 pp 的配对。"])
    mechanism(lines,root,evidence,detail)
    examined=sum(bool(r["train_exit_codes"]) for r in rows)
    lines.extend(["","## 复核与适用范围","",
                  f"逐份比对训练 JSON 和检查点的 SHA-256。联合锁内 {len(audited)} 份权重同时通过锁定元数据、正式验证命中数及分母、"
                  "测试重放身份和文件哈希校验；已核对实际测试记录集合与锁定名单一致。"
                  f"在 {len(rows)} 次训练中，{examined} 次有对应的退出记录；可归属的非零退出记录共 {sum(l['code']!=0 for l in logs)} 份。"
                  "逐作业时长相加是设备训练时间，并行实验的墙钟时间另计。训练进程内记录的峰值内存以 GiB 表示。",
                  "", "Roman 划分共享图和部分节点，arxiv 的三个重复共享验证节点和测试节点。各阶段的样本波动不足以支持对未见图的泛化或显著性判断。"
                  "补充配置根据内部开发信号构造，尤其是组合项可能同时改变模型容量和节点输入；应以新种子与官方配对的表现判断其稳定性。",
                  "", "[逐作业汇总](training_summary.csv) · [配对明细](evidence/paired_details.csv) · "
                  "[联合验证决策](evidence/combined-validation.json) · [联合锁](evidence/combined-lock.json) · "
                  "[逐权重重放核验](evidence/replay_audit.json) · [退出记录](evidence/exit_audit.json)。"
                  "evidence/results 中保存对应的开发、官方验证及测试原始 JSON。检查点及逐轮训练日志留在运行归档。"])
    core_appendix(lines,root,evidence,audited)
    readout_appendix(lines,root,evidence,items)
    (out/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    files = [out/"实验结果.md",out/"training_summary.csv",*sorted(evidence.rglob("*"))]
    checksum_rows = {p.relative_to(out).as_posix():digest(p) for p in files
                     if p.is_file() and p != evidence/"delivery_sha256.json"}
    write_json(evidence/"delivery_sha256.json",checksum_rows)
    print(json.dumps(dict(trainings=len(rows),replays=len(audited),winners={d:v["winner"] for d,v in decision.items()},
                          output=str(out)),ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)


if __name__=="__main__":
    main()
