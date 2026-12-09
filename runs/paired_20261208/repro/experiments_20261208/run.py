"""Prepare, select, refit and evaluate the frozen two-model comparison."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from ablations.protocol import DATASETS, ROOT, sha256
from experiments_20261208.data_protocol import load_graph, make_partitions
from experiments_20261208.fit import fit, predict, score_logits
from nofo_device import accelerator_backend, resolve_device


VERSION = "20261208"
POOL = 261208001
DEV = list(range(261208101, 261208104))
CONFIRM = list(range(261208201, 261208211))
METHODS = ("nofo", "grok")
SPACES = ROOT / "experiments_20261208" / "spaces.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("Recorded content changed at %s" % path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def save_file(path, save):
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    try:
        with tmp.open("wb") as stream:
            save(stream)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def configure(device):
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif device.type == "npu":
        backend = accelerator_backend(device)
        backend.matmul.allow_hf32 = False
        backend.conv.allow_hf32 = False
    torch.use_deterministic_algorithms(True)


def runtime_metadata(device):
    """Record the configured execution backend for training and checkpoint replay."""
    backend = accelerator_backend(device)
    cuda = device.type == "cuda"
    deterministic_flag = getattr(torch, "are_deterministic_algorithms_enabled", None)
    metadata = dict(
        device=str(device), hardware=backend.get_device_name(device) if backend else platform.processor(),
        python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__,
        cuda=torch.version.cuda if cuda else None, tf32=torch.backends.cuda.matmul.allow_tf32 if cuda else None,
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG") if cuda else None,
        # Older PyTorch provides the setter used by configure() without a matching getter.
        deterministic=deterministic_flag() if deterministic_flag is not None else True,
    )
    if device.type == "npu":
        import torch_npu
        metadata.update(torch_npu=str(torch_npu.__version__),
                        hf32_matmul=backend.matmul.allow_hf32, hf32_conv=backend.conv.allow_hf32)
    return metadata


def sources():
    names = ["nofo_device.py", "ablations/protocol.py", "ablations/models.py", "models/nofo_multiscale.py",
             "models/nofo_output_filter.py", "models/model_DTGFKAN.py", "models/nofo_experimental.py",
             "scripts/train_nofo_candidates.py", "grokformer_reproduction/upstream/model.py"]
    names.extend("experiments_20261208/" + f for f in ("data_protocol.py", "fit.py", "run.py", "search_space.py", "spaces.json"))
    return {name: sha256(ROOT / name) for name in names}


def problem(ds):
    data = load_graph(ROOT, ds)
    data.metadata["cache_sha256"] = sha256(ROOT / "data" / (ds + ".pt"))
    dev, confirm, pool = make_partitions(data.y, data.eligible, POOL, DEV, CONFIRM)
    return data, dev, confirm, pool


def prepare(out, device):
    if (out / "protocol.json").exists():
        verify_protocol(out, device)
    spaces = read(SPACES)
    manifest = {}
    for ds in DATASETS:
        data, dev, confirm, pool = problem(ds)
        meta = out / ds / "data.json"
        immutable(meta, data.metadata)
        immutable(out / ds / "pool.json", pool)
        split_meta = {}
        arrays = {}
        for seed, split in {**dev, **confirm}.items():
            split_meta[str(seed)] = split.metadata
            for key in ("train", "valid", "test"):
                arrays["%s_%s" % (seed, key)] = getattr(split, key).cpu().numpy()
        index_file = out / ds / "indices.npz"
        if not index_file.exists():
            save_file(index_file, lambda f: np.savez_compressed(f, **arrays))
        with np.load(index_file, allow_pickle=False) as archive:
            if set(archive) != set(arrays) or any(not np.array_equal(archive[k], a) for k, a in arrays.items()):
                raise ValueError("Mismatch in split archive %s" % ds)
        immutable(out / ds / "splits.json", split_meta)
        if any(len(spaces[ds][arm]["candidates"]) != 24 for arm in METHODS):
            raise ValueError("Expected 24 candidates for each method on " + ds)
        manifest[ds] = {file: sha256(out / ds / file) for file in ("data.json", "pool.json", "indices.npz", "splits.json")}
        del data
    immutable(out / "protocol.json", dict(version=VERSION, datasets=manifest, source_sha256=sources(),
              pool_seed=POOL, dev_seeds=DEV, confirm_seeds=CONFIRM, candidates=24,
              arms=list(METHODS), epoch_cap=2000, patience=200, metric="test node micro accuracy",
              secondary="macro recall over classes represented in that test set",
              candidate_rule=["max mean inner validation accuracy", "min mean inner validation CE", "min candidate ID"],
              epoch_rule="first max unfiltered validation accuracy; stop on validation CE",
              testing="open test metrics only after all 12 configurations and 120 confirmation fits are sealed",
              uncertainty="paired differences across ten repeated masks and initializations in the same transductive graph; descriptive 95% paired t interval; two-sided six-graph Holm",
              **runtime_metadata(device)))


def verify_protocol(out, device=None):
    p = read(out / "protocol.json")
    if p["source_sha256"] != sources() or p["version"] != VERSION:
        raise ValueError("Source or candidate manifest differs from the pre-training protocol")
    if device is not None:
        for key, value in runtime_metadata(device).items():
            if p.get(key) != value:
                raise ValueError(f"Current {key} differs from the prepared protocol: {value!r} vs {p.get(key)!r}")
    return p


def run_fit(folder, ds, method, seed, candidate, split, graph, labels, nclass, phase, protocol_digest):
    cfg = candidate["config"]
    identity = dict(dataset=ds, method=method, phase=phase, seed=seed, candidate_id=candidate["id"],
                    config=cfg, split_hashes=split.metadata["index_sha256"], protocol_sha256=protocol_digest)
    path = folder / "result.json"
    if path.exists():
        row = read(path)
        if any(row[k] != v for k, v in identity.items()) or any(sha256(folder / f) != h for f, h in row["files"].items()):
            raise ValueError("Conflicting prior result in %s" % folder)
        return row
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(cfg)
    t = options.pop("t", 0.)
    visible = torch.full_like(labels, -1)
    for idx in (split.train, split.valid):
        visible[idx] = labels[idx]
    metrics, state = fit(method, options, seed, graph, visible, split.train, split.valid,
                         nclass=nclass, max_epochs=cfg["epoch"], patience=cfg["patience"], t=t)
    history = metrics.pop("history")
    save_file(folder / "history.npz", lambda f: np.savez_compressed(f,
              val_accuracy=np.array([r["val_accuracy"] for r in history]),
              val_loss=np.array([r["val_loss"] for r in history])))
    save_file(folder / "best.pt", lambda f: torch.save(state, f))
    val_pred = predict(method, options, state, graph, split.valid, nclass=nclass, t=t)
    replay = score_logits(val_pred, visible[split.valid])
    if replay["accuracy"] != metrics["val_accuracy"]:
        raise ValueError("Validation checkpoint mismatch at %s" % folder)
    save_file(folder / "val.npz", lambda f: np.savez_compressed(f, index=split.valid.numpy(),
              labels=visible[split.valid].numpy(), logits=val_pred.cpu().numpy()))
    files = {f: sha256(folder / f) for f in ("history.npz", "best.pt", "val.npz")}
    record = dict(identity, **metrics, files=files)
    immutable(path, record)
    print(ds, method, phase, candidate["id"], seed, "epochs", metrics["epochs"], flush=True)
    return record


def dataset_work(args):
    ds, out = args.dataset, args.output
    proto = verify_protocol(out, args.device)
    data, dev, confirm, _ = problem(ds)
    if data.metadata != read(out / ds / "data.json"):
        raise ValueError("Graph metadata changed in %s" % ds)
    split_meta = read(out / ds / "splits.json")
    for seed, split in {**dev, **confirm}.items():
        if split_meta[str(seed)] != split.metadata:
            raise ValueError("Split changed in %s" % ds)
    for name, h in proto["datasets"][ds].items():
        if sha256(out / ds / name) != h:
            raise ValueError(name)
    graph = tuple(v.to(args.device) for v in (data.e, data.u, data.x))
    labels = data.y.cpu()
    nclass = int(labels[data.eligible].max()) + 1
    protocol_digest = sha256(out / "protocol.json")
    spaces = read(SPACES)[ds]
    if args.stage == "dev":
        for method in METHODS:
            for c in spaces[method]["candidates"]:
                folder = out / ds / method / "dev" / ("%02d" % c["id"])
                rows = [run_fit(folder / str(seed), ds, method, seed, c, dev[seed],
                                graph, labels, nclass, "dev", protocol_digest) for seed in DEV]
                immutable(folder / "summary.json", dict(candidate_id=c["id"], config=c["config"],
                          val_accuracy=mean(r["val_accuracy"] for r in rows), val_loss=mean(r["val_loss"] for r in rows),
                          result_sha256=[sha256(folder / str(seed) / "result.json") for seed in DEV]))
        return
    frozen = read(out / "global_freeze.json")
    if frozen["protocol_sha256"] != protocol_digest:
        raise ValueError("Wrong freeze")
    for method in METHODS:
        c = frozen["winners"][ds][method]
        for seed in CONFIRM:
            split = confirm[seed]
            folder = out / ds / method / "confirm" / str(seed)
            if args.stage == "refit":
                run_fit(folder, ds, method, seed, c, split, graph, labels, nclass, "confirm", protocol_digest)
                continue
            seal = read(out / "refit_seal.json")
            result = read(folder / "result.json")
            key = "%s/%s/%s" % (ds, method, seed)
            if (seal["freeze_sha256"] != sha256(out / "global_freeze.json") or
                    sha256(folder / "result.json") != seal["results"][key] or
                    sha256(folder / "best.pt") != result["files"]["best.pt"]):
                raise ValueError("Checkpoint seal mismatch: " + key)
            cfg = dict(c["config"])
            t = cfg.pop("t", 0.)
            state = torch.load(folder / "best.pt", map_location="cpu")
            z = predict(method, cfg, state, graph, split.test, nclass=nclass, t=t).cpu()
            y = labels[split.test]
            pred = z.argmax(1)
            cm = torch.bincount(y*nclass+pred, minlength=nclass*nclass).reshape(nclass, nclass)
            present = cm.sum(1) > 0
            predpath = folder / "test.npz"
            arrays = dict(index=split.test.numpy(), labels=y.numpy(), logits=z.numpy())
            if predpath.exists():
                with np.load(predpath, allow_pickle=False) as a:
                    if any(not np.array_equal(a[k], v) for k,v in arrays.items()):
                        raise ValueError("Prediction archive mismatch: " + key)
            else:
                save_file(predpath, lambda f: np.savez_compressed(f, **arrays))
            immutable(folder / "test.json", dict(seed=seed, dataset=ds, method=method, candidate_id=c["id"],
                      accuracy=int(cm.diag().sum())/len(y), correct=int(cm.diag().sum()), n=len(y),
                      macro_recall=float((cm.diag()[present].double()/cm.sum(1)[present]).mean()),
                      test_ce=score_logits(z,y)["loss"], confusion=cm.tolist(), test_sha256=sha256(predpath),
                      fit_sha256=sha256(folder/"result.json"), seal_sha256=sha256(out/"refit_seal.json")))


def freeze(out):
    verify_protocol(out)
    spaces = read(SPACES)
    winners, evidence = {}, {}
    for ds in DATASETS:
        winners[ds] = {}
        for method in METHODS:
            rows = []
            for c in spaces[ds][method]["candidates"]:
                folder = out / ds / method / "dev" / ("%02d" % c["id"])
                r = read(folder / "summary.json")
                records = [read(folder / str(seed) / "result.json") for seed in DEV]
                if (r["candidate_id"] != c["id"] or r["config"] != c["config"]
                    or any(rec["phase"] != "dev" or rec["seed"] != seed or "test_accuracy" in rec
                           or rec["config"] != c["config"] for rec, seed in zip(records, DEV))
                    or r["result_sha256"] != [sha256(folder / str(seed) / "result.json") for seed in DEV]
                    or any(r[metric] != mean(rec[metric] for rec in records) for metric in ("val_accuracy","val_loss"))):
                    raise ValueError(str(folder))
                evidence[f"{ds}/{method}/{c['id']}"] = sha256(folder/"summary.json")
                rows.append((r,c))
            selected,c = min(rows, key=lambda item:(-item[0]["val_accuracy"],item[0]["val_loss"],item[1]["id"]))
            winners[ds][method] = dict(c, mean_dev_accuracy=selected["val_accuracy"], mean_dev_ce=selected["val_loss"])
    immutable(out / "global_freeze.json", dict(protocol_sha256=sha256(out/"protocol.json"),
              search_summaries=evidence, winners=winners))


def refit_seal(out):
    frozen = read(out/"global_freeze.json")
    hashes = {}
    for ds in DATASETS:
        for m in METHODS:
            for seed in CONFIRM:
                folder = out/ds/m/"confirm"/str(seed)
                r = read(folder/"result.json")
                c = frozen["winners"][ds][m]
                if (r["config"]!=c["config"] or r["candidate_id"]!=c["id"] or r["seed"]!=seed
                        or r["phase"]!="confirm" or r["method"]!=m or r["dataset"]!=ds
                        or r["protocol_sha256"]!=frozen["protocol_sha256"]
                        or any(sha256(folder/f)!=h for f,h in r["files"].items())):
                    raise ValueError(str(folder))
                hashes[f"{ds}/{m}/{seed}"] = sha256(folder/"result.json")
    immutable(out/"refit_seal.json", dict(freeze_sha256=sha256(out/"global_freeze.json"), results=hashes))


def all_datasets(args, stage):
    order = ("pubmed", "cora", "actor", "photo", "citeseer", "texas")
    def worker(ds):
        log = args.output / (ds+".log")
        with log.open("ab") as stream:
            subprocess.run([sys.executable, "-B", "-u", "-m", "experiments_20261208.run", stage,
                           "--dataset", ds, "--output", str(args.output), "--device", str(args.device)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(worker, order))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("all","prepare","dev","freeze","refit","evaluate"))
    p.add_argument("--output", type=Path, help="Output directory (default: ../results_npu for NPU, ../results otherwise)")
    p.add_argument("--dataset",choices=DATASETS)
    p.add_argument("--device", default="cuda:0", help="Execution device: cpu, cuda:N or npu:N")
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    args=p.parse_args()
    if args.output is None:
        args.output = ROOT.parent / ("results_npu" if args.device.partition(":")[0] == "npu" else "results")
    args.output=args.output.resolve()
    if args.stage != "freeze":
        args.device = resolve_device(args.device)
        configure(args.device)
    if args.stage in ("dev","refit","evaluate"):
        if args.dataset is None:
            p.error("This stage needs --dataset")
        with lock(args.output/args.dataset/".worker.lock"):
            dataset_work(args)
        return
    with lock(args.output/".driver.lock"):
        if args.stage in ("prepare","all"):
            prepare(args.output,args.device)
        if args.stage=="all":
            all_datasets(args,"dev")
        if args.stage in ("freeze","all"):
            freeze(args.output)
        if args.stage=="all":
            all_datasets(args,"refit")
            refit_seal(args.output)
            all_datasets(args,"evaluate")
            immutable(args.output/"completed.json", dict(version=VERSION,
                      seal_sha256=sha256(args.output/"refit_seal.json"),
                      tests={f"{d}/{m}/{s}":sha256(args.output/d/m/"confirm"/str(s)/"test.json")
                             for d in DATASETS for m in METHODS for s in CONFIRM}))


if __name__=="__main__":
    main()
