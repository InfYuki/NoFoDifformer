"""Generate the final large-graph search and freeze decisions from paired validation counts."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


ROMAN, ARXIV = "roman-empire", "ogbn-arxiv"
UNITS = {ROMAN: 3, ARXIV: 2}
SEED, REPEAT = 642, 742
CAP = {
    ROMAN: {"baseline": (4, 128, 128), "depth5": (5, 128, 128), "depth6": (6, 128, 128),
            "ff256": (4, 128, 256), "depth5ff256": (5, 128, 256)},
    ARXIV: {"baseline": (3, 128, 128), "narrow96": (3, 96, 128), "wide256": (3, 256, 256),
            "ff384": (3, 128, 384), "depth4ff256": (4, 128, 256)},
}
ARCH = ("anchor_diff", "anchor_mean", "anchor_replace", "node_fourier", "node_gelu", "node_fourier_fixed", "spectral57")
FEATURE = ("walk_structure", "walk_context")
EXT = ("swiglu", "residual_block", "full_learned", "full_fixed")
DEPTH_TAIL = {ROMAN: {"depth8": (8, 128, 128), "depth10": (10, 128, 128)}, ARXIV: {}}
REG = {"input_low": ("--input-dropout", ".20"), "block_low": ("--block-dropout", ".20"),
       "regularized": ("--block-dropout", ".25", "--lr", ".003", "--decay", ".0001")}
FIRST = ("capacity", "architecture", "features", "extended")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    if path.exists():
        if load(path) != obj:
            raise FileExistsError(path)
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def job(ds, variant, unit, seed, official=False):
    # A combination carries at most one configuration from each family.
    parts = variant.split("+")
    capacities = {**CAP[ds], **DEPTH_TAIL[ds]}
    capacity = next((v for v in parts if v in capacities), "baseline")
    feature = next((v for v in parts if v in (*FEATURE, "citation_age")), None)
    arch = next((v for v in parts if v in (*ARCH, *EXT)), None)
    reg = next((v for v in parts if v in REG), None)
    if any(v not in {*capacities, *FEATURE, "citation_age", *ARCH, *EXT, *REG} for v in parts):
        raise KeyError(variant)
    depth, hidden, ffn = capacities[capacity]
    mod = "large_graph_opt.round4.run"
    flags = ["--graph-depth", str(depth), "--hidden-dim", str(hidden), "--ffn-width", str(ffn)]
    if arch or reg:
        mod = "large_graph_opt.round6.run"
        flags.extend(["--variant", arch or "baseline", "--config-name", variant, *REG.get(reg, ())])
    if feature:
        flags.extend(["--extra-features", f"features/{ds}-{feature}.npy"])
    return dict(name=f"{ds}-{variant}-u{unit}-s{seed}", dataset=ds, unit=unit, seed=seed,
                arm="baseline" if ds == ROMAN else "quadratic", preset="default", module=mod,
                variant=variant, args=flags + (["--official"] if official else []))


def rows(phase):
    return load(f"{phase}.json")


def report(j, phase, official=False):
    folder = Path("results", j.get("source", phase), j["name"])
    data = load(folder / ("official_validation.json" if official else "development.json"))
    if any(data[k] != j[k] for k in ("dataset", "unit", "seed", "arm", "preset")):
        raise ValueError(folder)
    return data


def pairs(js, phases, baseline, official=False):
    result = []
    for j in js:
        phase = phases[j["name"]]
        base, basephase = baseline[(j["dataset"], j["unit"], j["seed"])]
        a, b = report(j, phase, official), report(base, basephase, official)
        keys = ("dataset", "unit", "seed", "partitions", "spectral_sha256", "edges_sha256")
        if any(a[k] != b[k] for k in keys) or a["score"]["total"] != b["score"]["total"]:
            raise ValueError(f"Pair mismatch: {j['name']}")
        ac, bc, n = a["score"]["correct"], b["score"]["correct"], b["score"]["total"]
        result.append(dict(unit=j["unit"], seed=j["seed"], correct=ac, reference=bc, total=n, pp=100*(ac-bc)/n))
    return dict(mean=statistics.mean(p["pp"] for p in result), wins=sum(p["pp"]>0 for p in result), pairs=result)


def measure(phases, official=False):
    alljobs = [(j,p) for p in phases for j in rows(p)]
    where = {j["name"]:p for j,p in alljobs}
    baseline = {(j["dataset"],j["unit"],j["seed"]):(j,p) for j,p in alljobs if j["variant"] == "baseline"}
    out = {}
    for ds in UNITS:
        variants = sorted({j["variant"] for j,p in alljobs if j["dataset"] == ds and j["variant"] != "baseline"})
        out[ds] = {v:pairs([j for j,p in alljobs if j["dataset"] == ds and j["variant"] == v],where,baseline,official)
                   for v in variants}
    return out


def make(phase):
    if phase in FIRST:
        def group(ds):
            if phase == "capacity":
                return CAP[ds]
            if phase == "architecture":
                return ARCH
            if phase == "extended":
                return (*EXT,*REG,*DEPTH_TAIL[ds])
            return FEATURE if ds == ROMAN else (*FEATURE,"citation_age")
        return [job(ds,v,u,SEED) for ds,n in UNITS.items() for v in group(ds) for u in range(n)]
    if phase == "combo":
        m = measure(FIRST)
        out = []
        for ds,n in UNITS.items():
            strongest = []
            for family in ((*CAP[ds],*DEPTH_TAIL[ds]), (*ARCH,*EXT), (*FEATURE,"citation_age"), REG):
                positive = [v for v in family if v in m[ds] and m[ds][v]["mean"]>0]
                if positive:
                    strongest.append(min(positive,key=lambda v:(-m[ds][v]["mean"],v)))
            strongest.sort(key=lambda v:(-m[ds][v]["mean"], v))
            if len(strongest) >= 2:
                variant = "+".join(strongest[:2])
                out.extend(job(ds,variant,u,SEED) for u in range(n))
        return out
    if phase == "confirm":
        m = measure([*FIRST,"combo"])
        write("screen-summary.json", m)
        out=[]
        for ds,n in UNITS.items():
            positive=sorted((v for v in m[ds] if m[ds][v]["mean"]>0), key=lambda v:(-m[ds][v]["mean"],v))
            if positive:
                out += [job(ds,v,u,REPEAT) for v in ["baseline",*positive[:4]] for u in range(n)]
        return out
    if phase=="official":
        first, second=load("screen-summary.json"),measure(["confirm"])
        write("confirm-summary.json",second)
        out=[]
        for ds in UNITS:
            eligible=[v for v,r in second[ds].items() if r["mean"]>0 and (r["mean"]+first[ds][v]["mean"])/2>=.10]
            ranked=sorted(eligible,key=lambda v:(-second[ds][v]["mean"]-first[ds][v]["mean"],v))
            if ranked:
                out += [job(ds,v,u,42+u,True) for v in ["baseline",*ranked[:2]] for u in range(10 if ds==ROMAN else 3)]
        return out
    if phase=="replay":
        m=measure(["official"],True)
        write("official-summary.json",m)
        out,lock=[],[]
        for ds in UNITS:
            eligible=[v for v,r in m[ds].items() if r["mean"]>0 and r["wins"] >= (6 if ds==ROMAN else 2)]
            if not eligible:
                continue
            winner=min(eligible,key=lambda v:(-m[ds][v]["mean"],v))
            for j in rows("official"):
                if j["dataset"]!=ds or j["variant"] not in (winner,"baseline"):
                    continue
                rec=report(j,"official",True)
                ck=Path("results","official",j["name"],"checkpoint.pt")
                if hashlib.sha256(ck.read_bytes()).hexdigest()!=rec["checkpoint_sha256"]:
                    raise ValueError(ck)
                item={k:rec[k] for k in ("dataset","unit","seed","arm","preset","checkpoint_sha256","partitions")}
                if "recipe" in rec:
                    item["recipe"]=rec["recipe"]
                item["validation_sha256"]=hashlib.sha256((ck.parent/"official_validation.json").read_bytes()).hexdigest()
                item["variant"]=j["variant"]
                lock.append(item)
                out.append(dict(j,source="official",args=[*j["args"],"--replay","--test","--lock","test-lock.json"]))
        write("test-lock.json",dict(checkpoints=lock))
        return out
    raise ValueError(phase)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*FIRST,"combo","confirm","official","replay"))
    args=parser.parse_args()
    write(args.phase+".json",make(args.phase))
