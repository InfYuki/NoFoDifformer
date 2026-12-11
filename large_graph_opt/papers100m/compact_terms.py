"""Compute full-graph Chebyshev terms, retaining output rows for official queries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import prepare


def save_array(path, arr):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.save(stream, arr, allow_pickle=False)
    temporary.replace(path)


def clear_completed_work(work, order):
    if work.exists():
        for k in range(order+1):
            (work / f"selected-{k}.npy").unlink(missing_ok=True)
            (work / f"full-{k}.npy").unlink(missing_ok=True)
        (work / "data.npz").unlink(missing_ok=True)
        (work / "edge.npy").unlink(missing_ok=True)
        work.rmdir()


def run(args):
    data, out = args.data.resolve(), args.out.resolve()
    meta = json.loads((data / "metadata.json").read_text())
    n, width = meta["nodes"], meta["width"]
    if meta["dataset"] != "ogbn-papers100M" or (n, width) != (prepare.NODES, prepare.WIDTH):
        raise ValueError("Unexpected source graph")
    ids = np.sort(np.concatenate([np.load(data / f"{s}.npy") for s in prepare.SPLITS]))
    if ids[0] < 0 or ids[-1] >= n or np.any(ids[1:] == ids[:-1]):
        raise ValueError("Invalid official query rows")
    x = prepare.checked(data / "x.npy", (n, width), np.float32)
    old_bank = prepare.load(data / "cheb.npy")
    out.mkdir(parents=True, exist_ok=True)
    with prepare.exclusive(out / ".lock"), ZipFile(args.archive) as archive:
        raw = prepare.member(archive, "raw/data.npz")
        ident = dict(order=args.order, raw_crc=raw.CRC, data=str(data), rows=len(ids),
                     operator=meta["operator"], version=1)
        state = out / "state.json"
        if state.exists() and json.loads(state.read_text()) != ident:
            raise ValueError("Incompatible output directory")
        if not state.exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Choose a fresh output directory")
        prepare.publish_json(state, ident)
        work = out / ".work"
        if (out / "metadata.json").exists():
            prepare.checked(out / "terms.npy", (len(ids), args.order+1, width+1), np.float16)
            if not np.array_equal(prepare.load(out / "ids.npy"), ids):
                raise ValueError("Published row IDs changed")
            clear_completed_work(work, args.order)
            return
        work.mkdir(exist_ok=True)
        parts = [slice(i, min(n, i+args.block)) for i in range(0, n, args.block)]
        graph = None
        for k in range(args.order+1):
            retained = work / f"selected-{k}.npy"
            full = work / f"full-{k}.npy"
            if retained.exists():
                continue
            if k and graph is None:
                if not (work / "edge.npy").exists():
                    prepare.extract(archive, "raw/data.npz", work / "data.npz")
                    with ZipFile(work / "data.npz") as rawzip:
                        prepare.extract(rawzip, "edge_index.npy", work / "edge.npy")
                    (work / "data.npz").unlink()
                graph, stats = prepare.normalized_graph(work / "edge.npy", parts)
                if stats != meta["graph"]:
                    raise ValueError("Normalized graph differs from baseline cache")
            if not full.exists():
                tmp = full.with_suffix(".partial")
                dest = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n,width+1))
                prev = prepare.load(work / f"full-{k-1}.npy") if k else None
                prev2 = prepare.load(work / f"full-{k-2}.npy") if k >= 2 else None
                def fill(s):
                    if k == 0:
                        dest[s, :-1] = x[s]
                        dest[s, -1] = 1.
                    else:
                        val = graph[s] @ prev
                        if k >= 2:
                            val *= 2.
                            val -= prev2[s]
                        dest[s] = val
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for _ in pool.map(fill, parts):
                        pass
                dest.flush()
                del dest, prev, prev2
                tmp.replace(full)
            full_values = prepare.load(full)
            values = full_values[ids].astype(np.float16)
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Nonfinite features at order {k}")
            if k < old_bank.shape[1]:
                sample = np.arange(0,len(ids),max(1,len(ids)//4096))
                if not np.allclose(values[sample], old_bank[ids[sample],k], atol=1e-3, rtol=1e-3):
                    raise ValueError(f"Baseline cache disagrees at order {k}")
            save_array(retained, values)
            del values, full_values
            (work / f"full-{k-2}.npy").unlink(missing_ok=True)
            print(f"Completed and checked order {k}/{args.order}",flush=True)
        shape = (len(ids), args.order+1, width+1)
        temp = out / "terms.partial"
        packed = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=shape)
        for k in range(args.order+1):
            packed[:,k] = prepare.checked(work / f"selected-{k}.npy", (len(ids),width+1), np.float16)
        packed.flush()
        del packed
        temp.replace(out / "terms.npy")
        save_array(out / "ids.npy",ids)
        prepare.publish_json(out / "metadata.json", dict(**ident, shape=shape, labels_read=False))
        clear_completed_work(work, args.order)
        print(f"Published {out}",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--order",type=int,default=12)
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--block",type=int,default=65536)
    args=p.parse_args()
    if min(args.order,args.workers,args.block)<1:
        p.error("Require positive order, workers and block")
    run(args)
