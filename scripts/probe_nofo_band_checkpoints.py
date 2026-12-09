"""Replay frozen band-residual development checkpoints and isolate four branches."""
import argparse
import hashlib
import inspect
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablations.protocol import DATASETS, accuracy, get_split, sha256
from models.nofo_multiscale import build_candidate
from scripts.train_nofo_candidates import read, write


ARM = "band_residual"
RETUNED = {"cora", "pubmed", "actor"}


def load_archive(path):
    options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location="cpu", **options)


def zero_output(_module, _inputs, output):
    return torch.zeros_like(output)


@torch.no_grad()
def probe(model, graph, valid, targets):
    model.eval()
    eigenvalues = graph[0]
    learned = model.alpha(torch.cat(model.eig_encoder(eigenvalues), dim=1))
    total = model.spectral_response(eigenvalues)
    with model.alpha.register_forward_hook(zero_output):
        affine = model.spectral_response(eigenvalues)
    if not torch.allclose(total, learned + affine):
        raise ValueError("Learned and affine responses do not reconstruct the full response")
    response_rms = {name: value.square().mean().sqrt().item() for name, value in
                    (("learned", learned), ("affine", affine), ("total", total))}

    def val_logits():
        return model(*graph)[valid]

    baseline = val_logits()
    scores = {"full": accuracy(baseline, targets)}
    for name, module in (("without_learned", model.alpha), ("without_global", model.mha),
                         ("without_second", model.mha.linear_q2)):
        with module.register_forward_hook(zero_output):
            scores[name] = accuracy(val_logits(), targets)

    coeff = model.band_coeff.clone()
    try:
        model.band_coeff.zero_()
        scores["without_affine"] = accuracy(val_logits(), targets)
    finally:
        model.band_coeff.copy_(coeff)
    if not torch.equal(baseline, val_logits()):
        raise ValueError("Restored model did not reproduce the full validation logits")
    return scores, response_rms


def audit_dataset(dataset, root, archive_hash, device):
    folder = root / dataset / ARM
    frozen = read(folder / "frozen.json")
    protocol_path = folder / "protocol.json"
    protocol = read(protocol_path)
    seeds = list(range(8101, 8104) if dataset in RETUNED else range(7101, 7104))
    if (frozen["arm"] != ARM or protocol["dataset"] != dataset or protocol["family"] != ARM
            or frozen["dev_seeds"] != seeds or protocol["dev_seeds"] != seeds
            or frozen["protocol_sha256"] != sha256(protocol_path)
            or protocol["upstream_sha256"] != archive_hash):
        raise ValueError("Frozen development protocol mismatch in %s" % folder)
    trial = folder / "trials" / ("%03d" % frozen["trial"])
    summary = read(trial / "summary.json")
    if any(summary[key] != frozen[key] for key in ("arm", "config", "trial", "dev_seeds", "val_accuracy")):
        raise ValueError("Selected development trial mismatch in %s" % trial)
    data_path = ROOT / "data" / (dataset + ".pt")
    if sha256(data_path) != protocol["data_sha256"]:
        raise ValueError("Data hash mismatch for %s" % dataset)
    e, u, x, labels = load_archive(data_path)
    labels = labels.argmax(1) if labels.ndim > 1 and labels.size(1) > 1 else labels.reshape(-1)
    graph = tuple(t.to(device) for t in (e, u, x))
    del e, u, x
    nclass = int(labels.max()) + 1
    rows = []
    for seed in seeds:
        path = trial / str(seed)
        record = read(path / "result.json")
        if (record["arm"] != ARM or record["seed"] != seed or record["config"] != frozen["config"]
                or "test_accuracy" in record):
            raise ValueError("Expected a matching development result in %s" % path)
        valid = get_split(labels, nclass, seed)[1]
        val_hash = hashlib.sha256(valid.numpy().tobytes()).hexdigest()
        if val_hash != record["split_hashes"][1]:
            raise ValueError("Validation split hash mismatch in %s" % path)
        model = build_candidate(ARM, frozen["config"], nclass, graph[2].size(1), device)
        checkpoint = path / "best.pt"
        model.load_state_dict(load_archive(checkpoint), strict=True)
        scores, rms = probe(model, graph, valid.to(device), labels[valid].to(device))
        rows.append(dict(seed=seed, trial=frozen["trial"], best_epoch=record["epoch"],
                         checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                         validation_nodes=len(valid), validation_sha256=val_hash,
                         archived_val_accuracy=record["val_accuracy"], val_accuracy=scores,
                         replay_matches=math.isclose(scores["full"], record["val_accuracy"],
                                                     rel_tol=0, abs_tol=1e-7),
                         response_rms=rms))
    return dict(frozen_sha256=sha256(folder / "frozen.json"), runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators", type=Path, required=True)
    parser.add_argument("--retuned", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="GrokFormer reproduction archive")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    archive_hash = sha256(args.archive / "upstream" / "model.py")
    datasets = {}
    for dataset in DATASETS:
        source = args.retuned if dataset in RETUNED else args.operators
        datasets[dataset] = audit_dataset(dataset, source, archive_hash, device)
        print("%s: probed three development checkpoints" % dataset, flush=True)
    matched = all(row["replay_matches"] for ds in datasets.values() for row in ds["runs"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, dict(torch_version=str(torch.__version__), device=str(device),
                            all_replays_match=matched, datasets=datasets))
    if not matched:
        print("Archived and replayed validation accuracies differ; see replay_matches in the output.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
