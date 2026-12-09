"""Independently replay all frozen confirmation checkpoints for one dataset."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from nofo_device import resolve_device
from ablations.protocol import DATASETS, ROOT, accuracy, get_split, sha256
from scripts.train_nofo_candidates import ARMS, CONFIRM, check_record_device, model_for, read, trial_path, write


def archive_predictions(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as out:
        temp = Path(out.name)
    try:
        with temp.open("wb") as out:
            np.savez_compressed(out, **arrays)
        with np.load(temp, allow_pickle=False) as saved:
            for key, expected in arrays.items():
                if not np.array_equal(saved[key], expected):
                    raise ValueError("Prediction archive verification failed: %s" % key)
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


@torch.no_grad()
def replay(input_dir, out, row, spec, seed, split, graph, y, grok):
    training_device = check_record_device(row, y.device, input_dir / "result.json")
    hashes = [hashlib.sha256(i.numpy().tobytes()).hexdigest() for i in split]
    identity = (seed, spec["arm"], spec["scale"], spec["config"], hashes)
    if tuple(row[k] for k in ("seed", "arm", "lr_scale", "config", "split_hashes")) != identity:
        raise ValueError("Split or frozen configuration mismatch at %s" % input_dir)
    net = model_for(spec["arm"], spec["config"], int(y.max()) + 1, graph[2].size(1), y.device, grok)
    checkpoint = input_dir / "best.pt"
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    net.eval()
    logits = net(*graph)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite replay logits at %s" % input_dir)
    arrays = {}
    metrics = {}
    for name, index in zip(("train", "val", "test"), split):
        device_index = index.to(y.device)
        subset = logits[device_index]
        truth = y[device_index]
        metrics[name + "_accuracy"] = accuracy(subset, truth)
        if name != "train" and metrics[name + "_accuracy"] != row[name + "_accuracy"]:
            raise ValueError("%s accuracy differs at %s: %r vs archived %r" %
                             (name, input_dir, metrics[name + "_accuracy"], row[name + "_accuracy"]))
        arrays[name + "_indices"] = index.numpy()
        arrays[name + "_labels"] = truth.cpu().numpy()
        arrays[name + "_predictions"] = subset.argmax(-1).cpu().numpy()
    archive_predictions(out, arrays)
    return dict(metrics, training_device=training_device, seed=seed, arm=spec["arm"], lr_scale=spec["scale"], split_hashes=hashes,
                checkpoint_sha256=sha256(checkpoint), result_sha256=sha256(input_dir / "result.json"),
                predictions=out.name, predictions_sha256=sha256(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/nofo_candidates",
                        help="Training output root with frozen.json and confirm/")
    parser.add_argument("--audit-dir", type=Path, help="Audit root; defaults to OUTPUT/replay")
    parser.add_argument("--archive", type=Path, help="Grok reproduction root containing upstream/model.py")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    folder = args.output / args.dataset
    destination = (args.audit_dir or args.output / "replay") / args.dataset
    archive = args.archive or next(p for p in (ROOT / "grokformer_reproduction", ROOT / "runs/grokformer_reproduction")
                                   if (p / "upstream/model.py").is_file())
    data_path = ROOT / "data" / (args.dataset + ".pt")
    manifest = {Path(path).name: digest for digest, path in
                (line.split(None, 1) for line in (archive / "data.sha256").read_text().splitlines() if line)}
    digest = sha256(data_path)
    if digest != manifest[data_path.name]:
        raise ValueError("Dataset hash mismatch: %s" % data_path)
    official = importlib.util.spec_from_file_location("official_grok", str(archive / "upstream/model.py"))
    module = importlib.util.module_from_spec(official)
    official.loader.exec_module(module)
    frozen = folder / "frozen.json"
    selection = read(frozen)
    device = resolve_device(args.device)
    selection_device = check_record_device(selection, device, frozen)
    if selection.get("device_provenance") == "unknown":
        selection_device = "unknown"
    jobs = selection["selected"]
    arms = [job["arm"] for job in jobs]
    if len(arms) != 3 or arms[0] != "original" or arms[2] != "grok" or arms[1] not in ARMS[1:-1]:
        raise ValueError("Unexpected frozen selection: %s" % arms)
    e, u, x, labels = torch.load(data_path, map_location="cpu")
    labels = labels.argmax(1) if labels.ndim > 1 and labels.size(1) > 1 else labels.reshape(-1)
    graph = tuple(t.to(device) for t in (e, u, x))
    del e, u, x
    y = labels.to(device)
    rows = []
    for seed in CONFIRM:
        split = get_split(labels, int(labels.max()) + 1, seed)
        for job in jobs:
            source = trial_path(folder, "confirm", seed, job["arm"], job["scale"])
            out = destination / ("%d_%s_predictions.npz" % (seed, source.name))
            rows.append(replay(source, out, read(source / "result.json"), job, seed, split, graph, y, module.GrokFormer))
        print(args.dataset, seed, "replayed", flush=True)
    write(destination / "summary.json", dict(dataset=args.dataset, dataset_sha256=digest,
          frozen_sha256=sha256(frozen), torch_version=str(torch.__version__), device=str(device), selection_device=selection_device, records=rows))


if __name__ == "__main__":
    main()
