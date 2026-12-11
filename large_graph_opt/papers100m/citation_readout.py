"""Blend frozen NoFo predictions with labels of directly cited/citing train nodes.

build reads official train labels and validation/test IDs, never their labels.
valid selects the two scalar mixture weights. test consumes a frozen choice.
This is a label-assisted inference variant and should be reported separately.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def label_counts(edges, queries, train, labels, nodes, classes, block):
    if (edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu"
            or queries.ndim != 1 or train.shape != labels.shape or train.ndim != 1
            or any(a.dtype.kind not in "iu" for a in (queries, train, labels))
            or not 0 < classes <= np.iinfo(np.int16).max or block < 1
            or np.any(queries[1:] <= queries[:-1]) or np.unique(train).size != len(train)
            or np.intersect1d(train, queries).size or not len(train) or not len(queries)
            or min(train.min(), queries.min()) < 0 or max(train.max(), queries.max()) >= nodes
            or labels.min() < 0 or labels.max() >= classes):
        raise ValueError("Invalid edge, split, or training label arrays")
    # Mapping by node ID avoids binary-searching all 1.6B edges. Only edges
    # between a query and a training node survive the streaming scan.
    query_row = np.full(nodes, -1, np.int32)
    query_row[queries] = np.arange(len(queries), dtype=np.int32)
    train_class = np.full(nodes, -1, np.int16)
    train_class[train] = labels
    contacts = [[], []]
    for i in range(0, edges.shape[1], block):
        src, dst = edges[:, i:i+block]
        if min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= nodes:
            raise ValueError("Edge endpoint outside graph")
        for parts, anchor, neighbor in ((contacts[0], src, dst), (contacts[1], dst, src)):
            row = query_row[anchor]
            keep = (row >= 0) & (train_class[neighbor] >= 0)
            if keep.any():
                parts.append(row[keep].astype(np.int64) * nodes + neighbor[keep].astype(np.int64))
    results = []
    for parts in contacts:
        counts = np.zeros((len(queries), classes), np.int32)
        if parts:
            pairs = np.unique(np.concatenate(parts))
            np.add.at(counts, (pairs // nodes, train_class[pairs % nodes]), 1)
            parts.clear()
        results.append(counts)
    return results


def build(args):
    import prepare
    data, out = args.data, args.out
    meta = json.loads((data / "metadata.json").read_text())
    if meta["dataset"] != "ogbn-papers100M" or meta["split"] != "time" or out.exists():
        raise ValueError("Expected official time split and fresh output directory")
    train, y = [np.load(data / f) for f in ("train.npy", "y_train.npy")]
    ids = np.sort(np.concatenate([np.load(data / f) for f in ("valid.npy", "test.npy")]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".citation-") as tmp:
        tmp = Path(tmp)
        edge = args.edge
        if edge is None:
            with ZipFile(args.archive) as archive:
                prepare.extract(archive, "raw/data.npz", tmp / "data.npz")
            edge = tmp / "edge.npy"
            with ZipFile(tmp / "data.npz") as raw:
                prepare.extract(raw, "edge_index.npy", edge)
        edges = np.load(edge, mmap_mode="r", allow_pickle=False)
        if edges.shape != (2, meta["edges"]):
            raise ValueError("Unexpected full-graph edge count")
        counts = label_counts(edges, ids, train, y, meta["nodes"], meta["num_classes"], args.block)
        del edges
        stage = tmp / "profiles"
        stage.mkdir()
        np.save(stage / "ids.npy", ids)
        for name, arr in zip(("outgoing","incoming"), counts):
            np.save(stage / (name + ".npy"), arr)
        identity = {f:digest(data/f) for f in ("train.npy","y_train.npy","valid.npy","test.npy")}
        (stage / "metadata.json").write_text(json.dumps(dict(source="official train labels only",
                input_sha256=identity, edges=meta["edges"], queries=len(ids)), indent=2))
        stage.rename(out)


def fuse(probs, outgoing, incoming, strength, outgoing_fraction):
    # Each directional estimate has two pseudo-observations from the model.
    # A node without any labeled neighbor receives the original probabilities.
    result = probs
    for count, portion in ((outgoing, outgoing_fraction), (incoming, 1-outgoing_fraction)):
        total = count.sum(-1, keepdim=True)
        result = result + (strength*portion) * (count - probs*total) / (2+total)
    return result


def evaluate(args):
    import torch
    from scaled_model import ScaledNoFo
    from scaled_train import Tables
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("npu"):
        import torch_npu
        torch.npu.set_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = ScaledNoFo(**checkpoint["model"])
    net.load_state_dict(checkpoint["state"], strict=True)
    net = net.eval().to(args.device)
    args.order = net.order
    ck = digest(args.checkpoint)
    ids = np.load(args.profiles / "ids.npy", mmap_mode="r")
    cache_meta = json.loads((args.profiles / "metadata.json").read_text())
    for name, required in cache_meta["input_sha256"].items():
        if digest(args.data / name) != required:
            raise ValueError("Label profile source mismatch: " + name)
    split = args.mode
    rows = np.sort(np.load(args.data / (split + ".npy")))
    where = np.searchsorted(ids, rows)
    if np.any(where >= len(ids)) or not np.array_equal(ids[where], rows):
        raise ValueError("Missing query IDs")
    counts = [np.load(args.profiles/(k+".npy"),mmap_mode="r") for k in ("outgoing","incoming")]
    if split == "valid":
        grid = [(0.,0.5)] + [(s, d) for s in (.25,.5,.75,1.) for d in (0.,.5,1.)]
    else:
        choice = json.loads(args.choice.read_text())
        # Separate seeds may share a validation-locked readout configuration.
        if (choice["split"] != "valid" or choice["profile_identity"] != cache_meta
                or choice["model"] != checkpoint["model"] or choice["precision"] != args.precision):
            raise ValueError("Expected frozen validation choice with matching profile provenance")
        grid = [tuple(choice["selected"])]
    (x, terms, y), n = Tables(args).split(split, 0, 1, torch.device("cpu"))
    hits = torch.zeros(len(grid), dtype=torch.int64, device=args.device)
    baseline = torch.zeros((), dtype=torch.int64, device=args.device)
    covered = 0
    with torch.no_grad():
        for i in range(0,n,args.batch_size):
            sl = slice(i,i+args.batch_size)
            dev = torch.device(args.device).type
            with torch.autocast(dev, dtype=torch.bfloat16) if args.precision == "bf16" else nullcontext():
                logits = net(x[sl].to(args.device), terms[sl].to(args.device)).float()
            probs = logits.softmax(-1)
            a,b = [torch.from_numpy(t[where[sl]]).to(args.device,torch.float32) for t in counts]
            labels = y[sl].to(args.device)
            baseline += (logits.argmax(-1)==labels).sum()
            covered += ((a+b).sum(-1)>0).sum().item()
            for j, cfg in enumerate(grid):
                hits[j] += (fuse(probs,a,b,*cfg).argmax(-1)==labels).sum()
    values = hits.tolist()
    j = int(np.argmax(values))  # ties prefer baseline, then smaller strength
    result = dict(split=split,count=n,baseline_hits=baseline.item(),covered=covered,
                  grid=grid,hits=values,selected=grid[j],selected_hits=values[j],
                  accuracy=values[j]/n,profile_identity=cache_meta,checkpoint_sha256=ck,
                  precision=args.precision,model=checkpoint["model"])
    if split == "valid" and "valid" in checkpoint:
        result["checkpoint_valid_hits"] = checkpoint["valid"]["hits"]
        result["baseline_replay_delta"] = result["baseline_hits"] - result["checkpoint_valid_hits"]
    if split == "test":
        result["validation_choice_sha256"] = digest(args.choice)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(args.out)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True,dest="mode")
    build_args=sub.add_parser("build")
    for name in ("data","out"):
        build_args.add_argument("--"+name,type=Path,required=True)
    source=build_args.add_mutually_exclusive_group(required=True)
    source.add_argument("--edge",type=Path)
    source.add_argument("--archive",type=Path)
    build_args.add_argument("--block",type=int,default=2_000_000)
    for kind in ("valid","test"):
        opts=sub.add_parser(kind)
        for name in ("data","profiles","checkpoint","out"):
            opts.add_argument("--"+name,type=Path,required=True)
        opts.add_argument("--terms-cache",type=Path)
        opts.add_argument("--symmetric-companion",type=Path)
        if kind=="test":
            opts.add_argument("--choice",type=Path,required=True)
        opts.add_argument("--device",default="npu:0")
        opts.add_argument("--precision",choices=("fp32","bf16"),default="bf16")
        opts.add_argument("--batch-size",type=int,default=512)
    args=p.parse_args()
    if min(getattr(args,"block",1),getattr(args,"batch_size",1))<1:
        p.error("Positive block and batch sizes required")
    if args.mode=="build":
        build(args)
    else:
        evaluate(args)
