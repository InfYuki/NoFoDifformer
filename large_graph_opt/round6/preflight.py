"""Audit prerequisite training units before a decision, then verify the official replay lock."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from large_graph_opt.round2.splits import development_indices, split_metadata
from large_graph_opt.round4.study import check, digest, feature_signature, valid_count
from large_graph_opt.round6 import study


ROMAN, ARXIV = study.ROMAN, study.ARXIV
PHASES = (*study.FIRST, "combo", "confirm", "official")
NEXT = {"combo": 4, "confirm": 5, "official": 6, "replay": 7, "verify_lock": 7}
IDENTITY = ("dataset", "unit", "seed", "arm", "preset")
OFFICIAL = {ROMAN: 10, ARXIV: 3}
DATA = Path("data")
# Byte digests of the published graph caches used by rounds three through five.
CANONICAL = {
    "nofo_cache/roman-empire/graph.pt": "d8437bb51f546cc970fe028e2a5410b0cd2a51d6ad4e6a6d91c0d69ac4f0abc8",
    "nofo_cache/roman-empire/splits.npz": "969c7b10ec3c9610a41b71ebf7707ce03b15ceb8d5772f289d114309ded87d88",
    "roman_empire.npz": "a58ba741d123bf892fe5c872138d07463d75a2e9012360b8dd78ac2d4766d428",
    "nofo_cache/ogbn-arxiv/graph.pt": "b99a56e4ada0d288fdd83243b484967231d52c924722d649c5e8d809c0ba1d7e",
    "nofo_cache/ogbn-arxiv/splits.npz": "129f37a215bc612c0bd5e29bfae67c6a49e054335915ad9e21d4ea6251a2b52d",
    "arxiv_edges.npz": "479aa56f1467d6eab18247adde08205a73518d3a05aab9d25cf46ae6364411a2",
    "arxiv/raw/node_year.csv.gz": "fb97e19d6003deb09197f6df6b10ea1ab86ee49d98885836c3c857ab58d897f3",
}


def edge_file(ds):
    return "roman_empire.npz" if ds == ROMAN else "arxiv_edges.npz"


@lru_cache(None)
def graph_info(ds):
    import torch

    e, u, x, y = torch.load(DATA / "nofo_cache" / ds / "graph.pt", weights_only=True, map_location="cpu")
    return (hashlib.sha256(e.contiguous().numpy().data).hexdigest(),
            hashlib.sha256(u.contiguous().numpy().data).hexdigest(), len(e), len(x), y.reshape(-1).numpy())


@lru_cache(None)
def partitions(ds, unit, official):
    index = unit if official and ds == ROMAN else 0
    with np.load(DATA / "nofo_cache" / ds / "splits.npz", allow_pickle=False) as split:
        train = split[f"train_{index}"]
        if official:
            return split_metadata((train, split[f"valid_{index}"]))
    return split_metadata(development_indices(ds, DATA, train, graph_info(ds)[4], unit))


def expected_jobs(phase, selected):
    if phase in study.FIRST:
        return study.make(phase)
    official = phase == "official"
    counts = OFFICIAL if official else study.UNITS
    return [study.job(ds, v, u, 42+u if official else study.REPEAT if phase == "confirm" else study.SEED, official)
            for ds, n in counts.items() for v in selected[ds] for u in range(n)]


def check_jobs(actual, expected, phase):
    def indexed(rows):
        result = {r["name"]: r for r in rows}
        check(len(result) == len(rows), f"{phase}: duplicate manifest names")
        return result

    left, right = indexed(actual), indexed(expected)
    check(left.keys() == right.keys(),
          f"{phase}: missing {sorted(right.keys()-left.keys())}, extra {sorted(left.keys()-right.keys())}")
    for name in right:
        check(left[name] == right[name], f"{phase}: unexpected command or identity for {name}")


def option(job, flag, default=None):
    flags = job["args"]
    return flags[flags.index(flag) + 1] if flag in flags else default


def check_configuration(j, r, files):
    ds, name = j["dataset"], j["name"]
    model, tr = r["model"], r["training"]
    arch = option(j, "--variant", "none")
    dp = .45 if ds == ROMAN else .30
    lr, decay = float(option(j, "--lr", .005)), float(option(j, "--decay", .0005))
    expected = dict(architecture="band_residual", optimization="original", k=3, num_freq=8, nheads=2, dim=16,
                    num_layers=1, Omega=50., delta_min=.25, norm="layer", weight_penalty=1e-4,
                    nlayer=int(option(j,"--graph-depth",4 if ds == ROMAN else 3)),
                    hidden_dim=int(option(j,"--hidden-dim",128)), ffn_width=int(option(j,"--ffn-width",128)),
                    feat_dropout=dp, tran_dropout=.4, prop_dropout=0., readout_dropout=dp, augment=arch,
                    kv_dropout=0. if arch == "anchor_replace" else .4, freq_no_decay=False,
                    lr=lr, decay=decay, preset="default")
    check(all(model.get(k) == v for k,v in expected.items()) and tr["lr"] == lr and tr["decay"] == decay,
          f"{name}: model or Adam hyperparameters differ from manifest")
    if j["module"] == "large_graph_opt.round6.run":
        block = float(option(j, "--block-dropout", .4))
        drop = dict(input=float(option(j,"--input-dropout",dp)), readout=dp, kv=expected["kv_dropout"],
                    attention_output=block, ffn_output=block, propagation=0.)
        check(r["variant"] == j["variant"] and r["architecture_variant"] == arch and r["effective_dropout"] == drop,
              f"{name}: architecture identity or effective dropout mismatch")
    source = option(j, "--extra-features")
    if source:
        features = feature_signature(Path(source))
        check(features["shape"][0] == graph_info(ds)[3] and features["dtype"] == "float32", f"{source}: invalid shape/dtype")
        files[source] = digest(Path(source))
    else:
        features = None
    check(r["extra_features"] == features, f"{name}: appended feature cache mismatch")
    if arch in ("full_learned", "full_fixed"):
        from large_graph_opt.round6.full_spectrum import cache_path

        path = cache_path(ds)
        files[path.as_posix()] = digest(path)
        check(r["full_spectrum_cache_sha256"] == files[path.as_posix()], f"{name}: full-spectrum cache changed")


def validate_job(phase, job, files):
    import torch

    ds, u, name = job["dataset"], job["unit"], job["name"]
    official = phase == "official"
    folder = Path("results", phase, name)
    report = folder / ("official_validation.json" if official else "development.json")
    r = study.load(report)
    tr = r["training"]
    check("test" not in r and all(r[k] == job[k] for k in IDENTITY), f"{name}: invalid validation identity")
    e, vectors, rank, _, _ = graph_info(ds)
    check(r["edges_sha256"] == files["data/"+edge_file(ds)] and r["spectral_sha256"] == e and
          r["basis_vectors_sha256"] == vectors and r["basis_rank"] == rank and r["basis_source"] == "official_cache"
          and r["precision"] == "torch.float32", f"{name}: graph or spectral input signature differs")
    parts = partitions(ds, u, official)
    check(r["partitions"] == parts and r["split"] == (u if ds == ROMAN and official else 0)
          and r["partition_seed"] == (42+u if ds == ROMAN and not official else None),
          f"{name}: incorrect partition or randomization")
    for key, part in (("selection","early"), ("score", "early" if official else "dev")):
        check(valid_count(r[key]) and r[key]["total"] == parts[part]["nodes"] and math.isfinite(r[key]["ce"]),
              f"{name}: incorrect {key} metric")
    check(not official or r["selection"] == r["score"], f"{name}: official validation scores disagree")
    check_configuration(job, r, files)
    ck = folder / "checkpoint.pt"
    check(digest(ck) == r["checkpoint_sha256"], f"{name}: incorrect checkpoint digest")
    checkpoint = torch.load(ck, map_location="cpu", weights_only=True)
    metadata = {k:v for k,v in r.items() if k not in ("training","score","selection","checkpoint_sha256")}
    check(checkpoint["metadata"] == metadata and all(tr[k] == v for k,v in metadata.items()) and
          checkpoint["epoch"] == tr["best_epoch"] and r["parameters"] > 0, f"{name}: checkpoint metadata mismatch")
    raw = study.load(folder / "training.json")
    trace = raw.pop("trace")
    check(raw == tr and tr["epochs"] == len(trace) and tr["valid"] == r["selection"]["accuracy"],
          f"{name}: training record mismatch")
    budget = ((2000 if official else 1200) if ds == ROMAN else (1000 if official else 700))
    patience = (300 if official else 200) if ds == ROMAN else 100
    check(tr["budget"] == budget and tr["patience"] == patience and 0 < tr["best_epoch"] <= len(trace) <= budget
          and math.isfinite(tr["seconds"]) and tr["seconds"] > 0, f"{name}: invalid budget, epoch or time")
    best = max(trace, key=lambda epoch: epoch["selection_correct"])
    check(best["epoch"] == tr["best_epoch"] and best["selection_correct"] == r["selection"]["correct"],
          f"{name}: checkpoint is not the earliest validation maximum")
    for i, step in enumerate(trace, 1):
        check(step["epoch"] == i and 0 <= step["selection_correct"] <= parts["early"]["nodes"] and
              all(math.isfinite(step[k]) for k in ("train_ce", "selection_ce")), f"{name}: invalid epoch {i}")
    lowest_epoch = min(trace, key=lambda step: step["selection_ce"])["epoch"]
    check(len(trace) == budget or len(trace) - lowest_epoch == patience, f"{name}: early stopping epoch differs")
    resource = tr["resources"]
    check(resource["seconds"] == tr["seconds"] and resource["peak_allocated_bytes"] > 0
          and resource["peak_reserved_bytes"] >= resource["peak_allocated_bytes"], f"{name}: invalid NPU resources")
    status = study.load(Path("logs", phase, name + ".exit.json"))
    dev = status["device"]
    check(status["code"] == 0 and type(dev) is int and 0 <= dev < 16, f"{name}: unsuccessful training process")
    cmd = status["cmd"]
    outarg = cmd[cmd.index("--out")+1]
    check(Path(outarg).parts[-3:] == ("results",phase,name), f"{name}: unexpected process output path")
    arguments = ["-Bu","-m",job["module"],"--dataset",ds,"--unit",str(u),"--seed",str(job["seed"]),
                 "--arm",job["arm"],"--preset",job["preset"],"--root","data","--edges","data/"+edge_file(ds),
                 "--out",outarg,"--device",f"npu:{dev}",*job["args"]]
    check(cmd[1:] == arguments, f"{name}: successful process used unexpected arguments")
    return r, dict(checkpoint_sha256=digest(ck), validation_sha256=digest(report),
                   training_sha256=digest(folder/"training.json"), exit_sha256=digest(Path("logs",phase,name+".exit.json")))


def scores(rows):
    result = {ds:{} for ds in study.UNITS}
    for (ds,v), group in rows.items():
        if v == "baseline":
            continue
        ref = rows[ds,"baseline"]
        pairs = []
        for unit, (_,a) in sorted(group.items()):
            b = ref[unit][1]
            check(all(a[k] == b[k] for k in ("seed","partitions","edges_sha256","spectral_sha256",
                                              "basis_vectors_sha256","precision")), f"Unpaired {ds}/{v}/{unit}")
            ac, bc, n = a["score"]["correct"], b["score"]["correct"], a["score"]["total"]
            pairs.append(dict(unit=unit,seed=a["seed"],correct=ac,reference=bc,total=n,pp=100*(ac-bc)/n))
        result[ds][v] = dict(mean=mean(p["pp"] for p in pairs), wins=sum(p["pp"]>0 for p in pairs), pairs=pairs)
    return result


def select(stage, measures, initial=None):
    selected = {}
    for ds, metrics in measures.items():
        def rank(variants):
            return sorted(variants,key=lambda v:(-metrics[v]["mean"],v))

        positives = rank(v for v,m in metrics.items() if m["mean"]>0)
        if stage == "combo":
            families = ((*study.CAP[ds],*study.DEPTH_TAIL[ds]), (*study.ARCH,*study.EXT),
                        (*study.FEATURE,"citation_age"), study.REG)
            leaders = {next((v for v in positives if v in family), None) for family in families}
            top = [v for v in positives if v in leaders]
            selected[ds] = ["+".join(top[:2])] if len(top) >= 2 else []
            continue
        if stage == "confirm":
            top = positives[:4]
        elif stage == "official":
            eligible = [v for v in positives if (metrics[v]["mean"] + initial[ds][v]["mean"])/2 >= .10]
            top = sorted(eligible,key=lambda v:(-metrics[v]["mean"]-initial[ds][v]["mean"],v))[:2]
        else:
            top = [v for v in positives if metrics[v]["wins"] >= (6 if ds == ROMAN else 2)][:1]
        selected[ds] = ["baseline",*top] if top else []
    return selected


def audit(stage):
    for cached in (digest, feature_signature, partitions, graph_info):
        cached.cache_clear()
    files = {}
    for rel, expected in CANONICAL.items():
        path = DATA/rel
        files[path.as_posix()] = digest(path)
        check(files[path.as_posix()] == expected, f"{path}: original data digest changed")
    manifest_hashes, evidence = {}, {}
    groups = defaultdict(dict)
    first = None
    selected = None
    model_configs = {}
    for phase in PHASES[:NEXT[stage]]:
        if phase not in study.FIRST:
            measures = scores(groups)
            selected = select(phase, measures, initial=first)
            if phase in ("confirm","official"):
                if phase == "confirm":
                    first = measures
                summary = "screen-summary.json" if phase == "confirm" else "confirm-summary.json"
                check(study.load(summary) == measures,f"{summary}: previous selection metrics changed")
                groups = defaultdict(dict)
        jobs = study.rows(phase)
        check_jobs(jobs,expected_jobs(phase,selected),phase)
        manifest_hashes[phase] = digest(Path(phase+".json"))
        for j in jobs:
            r, stamps = validate_job(phase,j,files)
            ds, v, u = j["dataset"], j["variant"], j["unit"]
            check(u not in groups[ds,v], f"Duplicate experiment unit {phase}/{ds}/{v}/{u}")
            groups[ds,v][u] = (j,r)
            config = {k:r.get(k) for k in ("model","architecture_variant","effective_dropout","parameters",
                      "basis_vectors_sha256","extra_features","full_spectrum_cache_sha256")}
            check(model_configs.setdefault((ds,v),config) == config, f"{ds}/{v}: architecture or input changed across runs")
            evidence[phase+"/"+j["name"]] = stamps
    outcome = scores(groups)
    next_phase = "replay" if stage == "verify_lock" else stage
    selected = select(next_phase,outcome,initial=first)
    result = dict(stage=next_phase, inputs_sha256=files, manifest_sha256=manifest_hashes,
                  training_units=len(evidence), evidence=evidence, selected=selected)
    preceding = {"confirm":"combo", "official":"confirm", "replay":"official"}.get(next_phase)
    if preceding:
        old = study.load(f"preflight-{preceding}.json")
        for field in ("inputs_sha256","manifest_sha256","evidence"):
            check(all(result[field].get(k) == v for k,v in old[field].items()),
                  f"{field}: inputs or training evidence changed after {preceding} decision")
    if next_phase == "replay":
        lock, replay = [], []
        for ds, entrants in selected.items():
            for v in entrants:
                for u,(job,r) in sorted(groups[ds,v].items()):
                    entry = {k:r[k] for k in (*IDENTITY,"checkpoint_sha256","partitions")}
                    entry.update(variant=v,validation_sha256=evidence["official/"+job["name"]]["validation_sha256"])
                    lock.append(entry)
                    replay.append(dict(job,source="official",args=[*job["args"],"--replay","--test","--lock","test-lock.json"]))
        result["expected_lock"] = lock
        if stage == "verify_lock":
            check(study.load("preflight-replay.json") == result, "Training evidence or graph inputs changed after lock decision")
            saved = study.load("test-lock.json")["checkpoints"]
            check(sorted(saved,key=lock_key) == sorted(lock,key=lock_key), "Test lock differs from eligible official checkpoints")
            check(study.load("official-summary.json") == outcome, "Official validation summary mismatch")
            check_jobs(study.rows("replay"),replay,"replay")
            test_indices = {}
            for ds, entrants in selected.items():
                if not entrants:
                    continue
                with np.load(DATA/"nofo_cache"/ds/"splits.npz", allow_pickle=False) as split:
                    test_indices[ds] = {}
                    for s in range(OFFICIAL[ds] if ds == ROMAN else 1):
                        ids = split[f"test_{s}"]
                        nodes = graph_info(ds)[3]
                        fit = np.concatenate((split[f"train_{s}"],split[f"valid_{s}"],ids))
                        check(ids.size and len(fit) == nodes and np.array_equal(np.sort(fit),np.arange(nodes)),
                              f"{ds}/{s}: official partitions do not cover the graph once")
                        test_indices[ds][str(s)] = dict(nodes=len(ids),sha256=hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest())
            result = dict(stage=stage, training_units=len(evidence), locked_units=len(lock),
                          test_indices=test_indices,
                          replay_manifest_sha256=digest(Path("replay.json")), test_lock_sha256=digest(Path("test-lock.json")),
                          preflight_replay_sha256=digest(Path("preflight-replay.json")))
    path = Path("preflight-"+stage+".json")
    study.write(path,result)
    return dict(stage=stage,training_units=len(evidence),selected=selected,path=str(path),sha256=digest(path))


def lock_key(entry):
    return (entry["dataset"],entry["variant"],entry["unit"],entry["seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=tuple(NEXT))
    print(json.dumps(audit(parser.parse_args().stage),allow_nan=False),flush=True)
