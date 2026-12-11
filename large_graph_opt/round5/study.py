"""Generate the registered arxiv training manifests, verify locked replay, and export results."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev

from large_graph_opt.round4 import study as previous


DATASET = "ogbn-arxiv"
RECIPES = ("default", "ema98", "ema995", "smooth05", "adamw", "cosine")
PHASES = ("r5_screen", "r5_confirm", "r5_official", "r5_test")
DEFAULT = RECIPES[0]
MODULE = "large_graph_opt.round5.run"
check, digest, read, emit = previous.check, previous.digest, previous.read, previous.emit


def jobs(phase, recipes):
    official = phase == "r5_official"
    result = []
    for recipe in recipes:
        for unit in range(3 if official else 2):
            seed = 42 + unit if official else 442 if phase == "r5_confirm" else 42
            result.append(dict(name=f"{DATASET}-{recipe}-u{unit}-s{seed}", dataset=DATASET, unit=unit, seed=seed,
                               arm="quadratic", preset="default", recipe=recipe, variant=recipe, module=MODULE,
                               args=["--recipe",recipe]+(["--official"] if official else [])))
    return result


def key(job):
    return job["recipe"],job["unit"],job["seed"]


def summary(pairs):
    units = sorted({p["unit"] for p in pairs})
    diffs = [p["delta_pp"] for p in pairs]
    refs = [100*p["reference_correct"]/p["total"] for p in pairs]
    acc = [100*p["correct"]/p["total"] for p in pairs]
    return dict(mean_pp=mean(mean(p["delta_pp"] for p in pairs if p["unit"]==unit) for unit in units),
                paired_sd_pp=stdev(diffs), positive=sum(d>0 for d in diffs), n=len(diffs), worst_pp=min(diffs),
                accuracy_pct=mean(acc), sd_pct=stdev(acc), reference_pct=mean(refs), reference_sd_pct=stdev(refs),
                time_ratio=sum(p["seconds"] for p in pairs)/sum(p["reference_seconds"] for p in pairs),pairs=pairs)


def compare(group, recipe, field="score"):
    pairs = []
    for (r,u,s),record in sorted(group.items()):
        if r!=recipe:
            continue
        base = group[(DEFAULT,u,s)]
        for k in ("partitions","edges_sha256","spectral_sha256","precision","parameters"):
            check(record[k]==base[k], f"Unmatched {k} for {recipe}/u{u}/s{s}")
        a,b = record[field],base[field]
        check(a["total"]==b["total"],f"Unpaired {field} denominators for {recipe}/u{u}/s{s}")
        pairs.append(dict(unit=u,seed=s,total=a["total"],correct=a["correct"],reference_correct=b["correct"],
                          delta_pp=100*(a["correct"]-b["correct"])/a["total"],
                          seconds=record["training"]["seconds"],reference_seconds=base["training"]["seconds"]))
    return summary(pairs)


def ordered(metrics, eligible):
    return sorted(eligible,key=lambda v:(-metrics[v]["mean_pp"],metrics[v]["time_ratio"],RECIPES.index(v)))


def folder(root, phase, j):
    return root/"results"/phase/j["name"]


def load_stage(root, phase, planned):
    group = {}
    for j in planned:
        directory = folder(root,phase,j)
        official = phase=="r5_official"
        report = directory/("official_validation.json" if official else "development.json")
        r = read(report)
        check(r.get("test") is None and all(r[k]==j[k] for k in previous.IDENTITY), f"Invalid identity {report}")
        tr = r["training"]
        check(tr["model"]==r["model"] and tr["partitions"]==r["partitions"],f"Inconsistent training record {report}")
        recipe = r.get("recipe",r["model"].get("recipe",tr.get("recipe")))
        check(recipe==j["recipe"],f"Unexpected training recipe {recipe} at {report}")
        rate={"ema98":.98,"ema995":.995}.get(recipe)
        expected=dict(optimizer="AdamW" if recipe=="adamw" else "Adam",label_smoothing=.05 if recipe=="smooth05" else 0.,
                      schedule="cosine" if recipe=="cosine" else "constant",min_lr=.0005 if recipe=="cosine" else .005,
                      ema_decay=rate,selection_weights="bias_corrected_post_step_ema" if rate else "model")
        check(r["training_strategy"]==tr["training_strategy"]==expected and tr["lr"]==.005 and tr["decay"]==.0005,
              f"Unregistered recipe settings in {report}")
        parts = r["partitions"]
        check(set(parts)==({"train","early"} if official else {"train","early","dev"}),f"Wrong partition set {report}")
        for k,part in (("score","early" if official else "dev"),("selection","early")):
            check(previous.valid_count(r[k]) and r[k]["total"]==parts[part]["nodes"],f"Wrong {k} counts {report}")
        check(all(previous.hash_value(parts[k]["sha256"]) for k in parts),f"Invalid split hash {report}")
        check(r["parameters"]>0 and r["split"]==0 and all(previous.hash_value(r[k]) for k in
              ("checkpoint_sha256","edges_sha256","spectral_sha256")),f"Missing training provenance {report}")
        check(math.isfinite(tr["seconds"]) and tr["seconds"]>0 and tr["budget"]==(1000 if official else 700)
              and 0<tr["best_epoch"]<=tr["epochs"]<=tr["budget"] and tr["patience"]==100,f"Wrong training budget {report}")
        check(digest(directory/"checkpoint.pt")==r["checkpoint_sha256"],f"Checkpoint hash mismatch {directory}")
        record = dict(r, name=j["name"], source_phase=phase, recipe=j["recipe"], report_sha256=digest(report))
        check(key(j) not in group,f"Duplicate training {key(j)}")
        group[key(j)]=record
    return group


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("manifest","summarize"))
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--root",type=Path,default=Path("."),help="Staging directory (or its results directory)")
    p.add_argument("--out",type=Path)
    p.add_argument("--lock-out",type=Path,default=Path("r5-lock.json"))
    p.add_argument("--report",type=Path,help="Export Round 5 Markdown, CSV and portable JSON evidence to this directory")
    return p.parse_args()


def reproducibility(root,official):
    archive={}
    for suffix in ("graph.pt","splits.npz","metadata.json"):
        source=root/"data"/"nofo_cache"/DATASET/suffix
        if source.is_file():
            archive[source.relative_to(root).as_posix()]=digest(source)
    code={}
    base=Path(__file__).resolve().parents[2]
    for relative in ("large_graph_opt/round5/run.py","large_graph_opt/round5/study.py",
                     "large_graph_opt/round3/run.py","large_graph_opt/round3/operators.py",
                     "large_graph_opt/round2/splits.py","large_graph_opt/features.py"):
        file=base/relative
        if file.is_file():
            code[relative]=digest(file)
    entries=[]
    for (recipe,unit,seed),r in official.items():
        entries.append(dict(**{k:r[k] for k in (*previous.IDENTITY,"model","parameters","partitions",
                                                  "edges_sha256","spectral_sha256","checkpoint_sha256")},
                            recipe=recipe,name=r["name"],source="r5_official",module=MODULE,
                            best_epoch=r["training"]["best_epoch"],validation_sha256=r["report_sha256"],
                            training_strategy=r.get("training_strategy",r["training"].get("training_strategy")),
                            correct=r["score"]["correct"],total=r["score"]["total"]))
    return dict(dataset=DATASET,checkpoints=entries,source_sha256=code,data_sha256=archive)


def verified_tests(root,official,manifest,lock,lock_path):
    check(read(lock_path)==lock,f"Changed lock or official inputs {lock_path}")
    expected=set()
    for j in manifest:
        path=folder(root,"r5_official",j)/"official_test.json"
        expected.add(path.resolve())
        record=official[key(j)]
        t=read(path)
        check(all(t[k]==record[k] for k in (*previous.IDENTITY,"checkpoint_sha256"))
              and t.get("recipe")==j["recipe"],f"Replayed a different model {path}")
        check(previous.valid_count(t["valid"]) and previous.valid_count(t["test"]) and
              all(t["valid"][k]==record["score"][k] for k in ("total","correct")),f"Frozen validation mismatch {path}")
        if t.get("lock_sha256") is not None:
            check(t["lock_sha256"]==digest(lock_path),f"Lock SHA mismatch {path}")
        record["test"],record["test_sha256"]=t["test"],digest(path)
    actual={p.resolve() for p in (root/"results"/"r5_official").glob("*/official_test.json")}
    check(actual==expected,"Found an official test record outside the registered lock")


def json_write(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def copy_to(source,target):
    target.parent.mkdir(exist_ok=True,parents=True)
    if source.resolve()!=target.resolve():
        copyfile(source,target)


def table(lines,headers,rows):
    lines.extend(["","| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)


def plus(x):
    return f"{x:+.3f}"


def anchor_section(root,evidence,lines):
    folder=root/"anchor"
    dev_path=folder/"dev.json"
    if not dev_path.is_file():
        return
    lines.extend(["","## 独立 CPU 标签锚定实验","",
                  "该分支使用第四轮冻结的二次传播默认权重。用拟合节点真实类别的独热编码减去模型的 softmax 概率，"
                  "在无向图上对该残差和拟合节点掩码各传播 k 步；逐节点用传播后掩码质量归一化残差，以 β 加回原概率，掩码质量为零处校正为零。"
                  "锚点只来自拟合节点，各阶段成绩与同一权重、同一 CPU 前向的原始输出配对。"
                  "该读出与上表五种训练策略分别选优。"])
    dev=read(dev_path)
    copy_to(dev_path,evidence/"anchor"/"dev.json")
    stages=[]
    def add(label,m):
        if not m:
            return
        ps=m["pairs"]
        deltas=[100*(p["correct"]-p["reference_correct"])/p["total"] for p in ps]
        check(all(0<=p["correct"]<=p["total"] and 0<=p["reference_correct"]<=p["total"] and
                  math.isclose(p["delta_pp"],dv,abs_tol=1e-9) for p,dv in zip(ps,deltas)) and
              math.isclose(mean(deltas),m["mean_pp"],abs_tol=1e-9),f"Inconsistent anchor source in {label}")
        acc=[100*p["correct"]/p["total"] for p in ps]
        ref=[100*p["reference_correct"]/p["total"] for p in ps]
        stages.append([label,f"{mean(ref):.2f} ± {stdev(ref):.2f}",f"{mean(acc):.2f} ± {stdev(acc):.2f}",
                       f"{plus(mean(deltas))} ± {stdev(deltas):.3f}",f"{sum(d>0 for d in deltas)}/{len(deltas)}"])
    selected=dev.get("selected")
    if selected:
        lines.extend(["",f"开发选定 k={selected['k']}、β={selected['beta']}。"])
    grid=dev.get("grid_metrics",[])
    if grid:
        table(lines,["k","β","开发 42 窗口 0 / 1（pp）","均值 pp"],
              [[m["k"],m["beta"]," / ".join(plus(p["delta_pp"]) for p in m["pairs"]),plus(m["mean_pp"])] for m in grid])
    for key,label in (("seed42","开发 42"),("seed242","复验 242"),("permuted_seed42","标签置换对照 42"),
                      ("permuted_seed242","标签置换对照 242")):
        add(label,dev.get(key))
    op,lp,tp=(folder/(p+".json") for p in ("official","lock","test"))
    if op.is_file():
        o=read(op)
        check(dev["passed"],"Independent official anchor has no development promotion")
        check(o["development_sha256"]==digest(dev_path),"Anchor official record refers to another development decision")
        add("官方验证",o["paired"])
        copy_to(op,evidence/"anchor"/op.name)
    else:
        o=None
    if lp.is_file():
        check(o is not None and o["passed"],"Independent anchor lock without official promotion")
        lock=read(lp)
        check(lock["selected"]==selected and lock["development_sha256"]==digest(dev_path)
              and lock["official_sha256"]==digest(op) and len(lock["checkpoints"])==3,"Inconsistent independent anchor lock")
        copy_to(lp,evidence/"anchor"/lp.name)
    if tp.is_file():
        t=read(tp)
        check(o is not None and o["passed"] and lp.is_file() and t["lock_sha256"]==digest(lp),
              "Independent anchor test without matching official lock")
        check(previous.hash_value(t["test_indices_sha256"]) and {(r["unit"],r["seed"]) for r in t["paired"]["pairs"]}
              =={(r["unit"],r["seed"]) for r in lock["checkpoints"]},"Independent anchor test/lock units differ")
        add("独立锁定测试",t["paired"])
        copy_to(tp,evidence/"anchor"/tp.name)
    if stages:
        table(lines,["阶段","原始 CPU 准确率 %","锚定 CPU 准确率 %","同权重配对差 ± SD（pp）","改善"],stages)
    if o is not None:
        compared=[("官方验证",o["paired"])]
        if tp.is_file():
            compared.append(("锁定测试",t["paired"]))
        table(lines,["锚定阶段","种子","原始命中","校正命中","分母","Δ pp"],
              [[label,p["seed"],p["reference_correct"],p["correct"],p["total"],plus(p["delta_pp"])]
               for label,m in compared for p in m["pairs"]])
    resource_path=folder/"resources.json"
    if resource_path.is_file():
        copy_to(resource_path,evidence/"anchor"/resource_path.name)
        lines.extend(["","CPU 读出的用时和资源测量范围见[独立计时记录](evidence/anchor/resources.json)。"])
    else:
        lines.extend(["","归档未单列 CPU 锚定推理的耗时与峰值内存，该分支复用既有模型权重，无新增训练。"])
    state=("已核对独立测试所引用的官方验证锁。" if tp.is_file() else
           "已通过官方门槛，等待独立锁后测试。" if o and o["passed"] else
           "未通过独立官方门槛，没有该分支的测试成绩。" if o else
           "开发已晋级，尚无归档官方结果。" if dev["passed"] else "止于开发门槛，没有该分支的官方测试成绩。")
    lines.extend(["",state+" [独立开发记录](evidence/anchor/dev.json)"])


def export(root,out,phases,records,lock_path):
    out=out.resolve()
    check(out!=root and (root/"results") not in (out,*out.parents),"Choose a separate delivery directory")
    evidence=out/"evidence"
    evidence.mkdir(parents=True,exist_ok=True)
    csv_rows=[]
    for phase,results in records.items():
        for (recipe,unit,seed),r in results.items():
            directory=root/"results"/phase/r["name"]
            filename="official_validation.json" if phase=="r5_official" else "development.json"
            tr,s=r["training"],r["score"]
            res=tr["resources"]
            test=r.get("test",{})
            row=dict(phase=phase,recipe=recipe,unit=unit,seed=seed,arm=r["arm"],preset=r["preset"],
                     parameters=r["parameters"],training_strategy=json.dumps(r.get("training_strategy",tr.get("training_strategy",{}))),
                     **{k:tr[k] for k in ("epochs","best_epoch","budget","patience","lr","decay","seconds")},
                     **{k:res.get(k) for k in ("forward_backward_seconds","peak_allocated_bytes","peak_reserved_bytes")},
                     correct=s["correct"],total=s["total"],accuracy_pct=100*s["accuracy"],ce=s.get("ce"),
                     macro_recall=s.get("macro_recall"),selection_correct=r["selection"]["correct"],
                     selection_total=r["selection"]["total"],test_correct=test.get("correct"),test_total=test.get("total"),
                     checkpoint_sha256=r["checkpoint_sha256"],validation_sha256=r["report_sha256"],
                     test_sha256=r.get("test_sha256"),source=(directory/filename).relative_to(root).as_posix())
            source=directory/filename
            copy_to(source,evidence/source.relative_to(root))
            if test:
                source=directory/"official_test.json"
                copy_to(source,evidence/source.relative_to(root))
            for p in (phase,"r5_test") if test else (phase,):
                exit_path=root/"logs"/p/(r["name"]+".exit.json")
                if exit_path.is_file():
                    exit_info=read(exit_path)
                    row[p+"_exit_code"]=exit_info["code"]
                    row[p+"_device"]=exit_info.get("device")
                    copy_to(exit_path,evidence/exit_path.relative_to(root))
            csv_rows.append(row)
    csv_path=out/"training_summary.csv"
    with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in csv_rows for k in row)))
        writer.writeheader()
        writer.writerows(csv_rows)
    for p,value in phases.items():
        json_write(evidence/(p+"-summary.json"),value)
        source=root/(p+".json")
        if source.is_file():
            copy_to(source,evidence/source.name)
    protocol=Path(__file__).with_name("协议.md")
    if protocol.is_file():
        copy_to(protocol,evidence/"协议.md")
    if phases.get("r5_test",{}).get("lock_sha256"):
        copy_to(lock_path,evidence/"r5-lock.json")
    total=len(csv_rows)
    replays=phases.get("r5_test",{}).get("replays",0)
    lines=["# ogbn-arxiv 第五轮实验结果","",
           f"本轮比较保留共享非谐波频率与精确二次传播的六种训练设置，共完成 {total} 次训练，"
           f"逐份核验检查点 SHA-256。独立锁后的正式测试已重放 {replays} 份权重。"]
    best=phases.get("r5_test",{}).get("selected",[])
    if best:
        m=phases["r5_test"]["metrics"][best[0]]
        lines.extend(["",f"官方验证选定 **{best[0]}**。锁定测试为 **{m['accuracy_pct']:.2f} ± {m['sd_pct']:.2f}%**，"
                      f"同轮 default 为 {m['reference_pct']:.2f} ± {m['reference_sd_pct']:.2f}%，"
                      f"配对差为 **{plus(m['mean_pp'])} ± {m['paired_sd_pp']:.3f} 个百分点**，{m['positive']}/3 个种子改善。"])
    elif "r5_test" in phases:
        lines.extend(["","本轮没有通过官方验证门槛的训练策略，未读取该分支的正式测试成绩。"])
    lines.extend(["","此前锁定的 arxiv 二次传播模型测试为 **72.81 ± 0.34%**。该数值仅作历史参照。"
                  "本轮增量均来自相同窗口、相同模型种子、当轮 default 和候选的逐单位配对。"
                  "三个官方种子共享同一时间划分和测试节点。所有 ± 表示样本标准差。","",
                  "## 开发筛查及交叉种子确认","",
                  "官方训练集内两个滚动时间窗分别按 ≤2014 / 2015 / 2016 与 ≤2015 / 2016 / 2017 拟合、选轮和打分。"
                  "各种子单独训练；内部预算上限 700 轮、官方 1000 轮，验证损失耐心均为 100。"
                  "首批种子 42 在两个时间窗的平均增量须为正，最多取两项在 442 复验；复验为正且两种子等权平均增量至少 +0.20 pp，"
                  "才取均值最高者进入官方验证。相同未舍入均值时先取耗时比更低者，再按预登记清单顺序。"])
    screen=phases["r5_screen"]["metrics"]
    confirm=phases.get("r5_confirm",{})
    desc={"ema98":"指数移动平均 0.98","ema995":"指数移动平均 0.995","smooth05":"标签平滑 0.05",
          "adamw":"AdamW","cosine":"余弦学习率"}
    drows=[]
    for v in sorted(screen,key=lambda name:-screen[name]["mean_pp"]):
        m=screen[v]
        crossed=confirm.get("metrics",{}).get(v)
        pooled=confirm.get("combined",{}).get(v)
        drows.append([v,desc[v],"/".join(plus(p["delta_pp"]) for p in m["pairs"]),plus(m["mean_pp"]),
                      "/".join(plus(p["delta_pp"]) for p in crossed["pairs"]) if crossed else "—",
                      plus(pooled["mean_pp"]) if pooled else "—",f"{m['time_ratio']:.2f}"])
    table(lines,["配置","改动","42 窗口 0 / 1（pp）","42 均值 pp","442 窗口 0 / 1（pp）","两种子均值 pp","初筛耗时倍数"],drows)
    official=phases.get("r5_official",{})
    if official.get("metrics"):
        lines.extend(["","## 同轮官方验证与锁定测试"])
        table(lines,["候选 / 阶段","候选准确率 %","同期 default %","配对均值 ± SD（pp）","改善数"],[
            [v+" / "+label,f"{m['accuracy_pct']:.2f} ± {m['sd_pct']:.2f}",
             f"{m['reference_pct']:.2f} ± {m['reference_sd_pct']:.2f}",f"{plus(m['mean_pp'])} ± {m['paired_sd_pp']:.3f}",
             f"{m['positive']}/{m['n']}"]
            for phase,label in (("r5_official","官方验证"),("r5_test","锁定测试"))
            for v,m in phases.get(phase,{}).get("metrics",{}).items()])
        lines.extend(["","官方验证需平均增量至少 +0.20 pp，且三个种子中至少两个严格改善。"
                      "在核对所有锁内权重、验证命中和分母后，逐份重放测试。"])
        table(lines,["阶段","候选","种子","候选命中","默认命中","分母","Δ pp"],[
            [label,v,p["seed"],p["correct"],p["reference_correct"],p["total"],plus(p["delta_pp"])]
            for phase,label in (("r5_official","官方验证"),("r5_test","锁定测试"))
            for v,m in phases.get(phase,{}).get("metrics",{}).items() for p in m["pairs"]])
    lines.extend(["","## 计算成本与现有证据",""])
    table(lines,["阶段","训练数","单设备训练时间合计（小时）","单次最高分配（GiB）"],[
        [p,len(rr),f"{sum(r['seconds'] for r in rr)/3600:.2f}",
         f"{max(r['peak_allocated_bytes'] for r in rr if r['peak_allocated_bytes'] is not None)/2**30:.2f}"
         if any(r["peak_allocated_bytes"] is not None for r in rr) else "未记录"]
        for p in records for rr in [[r for r in csv_rows if r["phase"]==p]] if rr])
    lines.extend(["","开发窗口共享训练图；新种子复验只改变模型训练随机性。官方证据来自同一图和同一时间验证/测试划分。"
                  "训练策略对非谐波频率外的参数同样起作用，单凭准确率变化无法识别频率分支的独立贡献。"
                  "每份权重的资源、选轮、命中、数据来源及 SHA-256 见[逐训练汇总](training_summary.csv)。"])
    anchor_section(root,evidence,lines)
    report=out/"round5报告.md"
    report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    paths=[report,csv_path,*evidence.rglob("*")]
    json_write(evidence/"delivery_sha256.json",{p.relative_to(out).as_posix():digest(p) for p in sorted(paths)
               if p.is_file() and p!=evidence/"delivery_sha256.json"})


def decide(args,root,first_jobs):
    phases={}
    records={}
    def publish(summary):
        emit(args.out,summary)
        if args.report:
            export(root,args.report,phases,records,args.lock_out)
    screen=load_stage(root,"r5_screen",first_jobs)
    records["r5_screen"]=screen
    m={v:compare(screen,v) for v in RECIPES[1:]}
    chosen=ordered(m,[v for v in RECIPES[1:] if m[v]["mean_pp"]>0])[:2]
    phases["r5_screen"]=dict(phase="r5_screen",runs=len(screen),metrics=m,selected=chosen)
    if args.phase=="r5_screen":
        publish(phases[args.phase])
        return
    confirm_jobs=jobs("r5_confirm",(DEFAULT,*chosen)) if chosen else []
    if args.phase=="r5_confirm" and args.command=="manifest":
        emit(args.out,confirm_jobs)
        return
    confirm=load_stage(root,"r5_confirm",confirm_jobs)
    records["r5_confirm"]=confirm
    pool={**screen,**confirm}
    for (recipe,unit,_),b in confirm.items():
        a=screen[(recipe,unit,42)]
        check(all(a.get(k)==b.get(k) for k in ("partitions","edges_sha256","spectral_sha256","model","parameters",
                                                "training_strategy")),f"Recipe or graph changed across seeds: {recipe}/{unit}")
    new={v:compare(confirm,v) for v in chosen}
    both={v:compare(pool,v) for v in chosen}
    finalist=ordered(both,[v for v in chosen if new[v]["mean_pp"]>0 and both[v]["mean_pp"]>=.20])[:1]
    phases["r5_confirm"]=dict(phase="r5_confirm",runs=len(confirm),metrics=new,combined=both,selected=finalist)
    if args.phase=="r5_confirm":
        publish(phases[args.phase])
        return
    official_jobs=jobs("r5_official",(DEFAULT,*finalist)) if finalist else []
    if args.phase=="r5_official" and args.command=="manifest":
        emit(args.out,official_jobs)
        return
    official=load_stage(root,"r5_official",official_jobs)
    records["r5_official"]=official
    om={v:compare(official,v) for v in finalist}
    winner=[v for v in finalist if om[v]["mean_pp"]>=.20 and om[v]["positive"]>=2]
    phases["r5_official"]=dict(phase="r5_official",runs=len(official),metrics=om,selected=winner)
    if args.phase=="r5_official":
        publish(phases[args.phase])
        return
    replay_jobs=official_jobs if winner else []
    lock=reproducibility(root,official)
    lock["winner"]=winner[0] if winner else None
    if args.command=="manifest":
        if replay_jobs:
            emit(args.lock_out,lock)
        work=root/"r5-training" if (root/"r5-training").is_dir() else root
        lock_arg=os.path.relpath(args.lock_out.resolve(),work)
        emit(args.out,[dict(j,source="r5_official",args=[*j["args"],"--replay","--test","--lock",lock_arg])
                       for j in replay_jobs])
        return
    if replay_jobs:
        verified_tests(root,official,replay_jobs,lock,args.lock_out)
    else:
        check(not list((root/"results"/"r5_official").glob("*/official_test.json")),
              "Unexpected test results without an eligible recipe")
    phases["r5_test"]=dict(phase="r5_test",replays=len(replay_jobs),metrics={v:compare(official,v,"test") for v in winner},
                           selected=winner,lock_sha256=digest(args.lock_out) if replay_jobs else None)
    publish(phases[args.phase])


def main():
    args=parse()
    root=args.root.resolve()
    if root.name=="results":
        root=root.parent
    screen=jobs("r5_screen",RECIPES)
    if args.command=="manifest" and args.phase=="r5_screen":
        emit(args.out,screen)
        return
    decide(args,root,screen)


if __name__=="__main__":
    main()
