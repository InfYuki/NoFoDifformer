"""Lock a complete run group, then replay its saved weights without model selection."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(a):
    records = []
    for pt in sorted(a.folder.glob("*.pt")):
        row = json.loads(pt.with_suffix(".json").read_text())
        records.append(dict(file=pt.name, sha256=digest(pt), split=row["split"], seed=row["seed"],
                            valid=row["valid"], best_epoch=row["best_epoch"]))
    keys = {(r["split"],r["seed"]) for r in records}
    expected = {(i,42+i) for i in range(10)} if a.dataset == "roman-empire" else {(0,i) for i in (42,43,44)}
    if len(records) != len(expected) or keys != expected:
        raise ValueError(f"Incomplete split/seed set {keys}")
    manifest = dict(dataset=a.dataset, format="archived_hidden" if a.archived_hidden else "full_band",
                    rationale=a.rationale, runs=records)
    with a.manifest.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def replay(a):
    from large_graph_opt.train_full_band import run
    m = json.loads(a.manifest.read_text())
    if a.output.exists():
        raise FileExistsError(a.output)
    records=[]
    for record in m["runs"]:
        pt = a.folder / record["file"]
        if digest(pt) != record["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {pt}")
        opts = SimpleNamespace(dataset=m["dataset"], root=a.root, edges=a.edges, device=a.device,
                               replay=pt, archived_hidden=m["format"]=="archived_hidden", out=a.folder,
                               seed=record["seed"], structure=False, hops=0, standardize=False, completion=0,
                               independent=False,depth=3,width=128,heads=2,order=3,attention_dropout=.4,
                               feature_dropout=.3,propagation_dropout=0.)
        row=dict(split=record["split"],seed=record["seed"],epoch=record["best_epoch"],sha256=record["sha256"])
        for part in (["valid","test"] if a.test else ["valid"]):
            opts.test=part=="test"
            stream=io.StringIO()
            with redirect_stdout(stream):
                run(opts,record["split"])
            metric=json.loads(stream.getvalue().strip().splitlines()[-1])
            if part=="valid" and abs(metric["correct"]-round(record["valid"]*metric["total"])) > 5:
                raise RuntimeError(f"Validation replay drift at {pt}: {metric}")
            row[part]=metric
        records.append(row)
    a.output.write_text(json.dumps(dict(manifest_sha256=digest(a.manifest), runs=records),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(required=True)
    f=cmd.add_parser("freeze")
    f.add_argument("--dataset",choices=["roman-empire","ogbn-arxiv"],required=True)
    f.add_argument("--archived-hidden",action="store_true")
    f.add_argument("--rationale",required=True)
    r=cmd.add_parser("replay")
    r.add_argument("--root",type=Path,required=True)
    r.add_argument("--edges",type=Path)
    r.add_argument("--device",required=True)
    r.add_argument("--output",type=Path,required=True)
    r.add_argument("--test",action="store_true")
    for sub,fn in ((f,freeze),(r,replay)):
        sub.add_argument("--folder",type=Path,required=True)
        sub.add_argument("--manifest",type=Path,required=True)
        sub.set_defaults(fn=fn)
    args=parser.parse_args()
    args.fn(args)
