"""Independently replay published checkpoints on a peer NPU in original rank partitions."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(4 << 20), b""):
            result.update(piece)
    return result.hexdigest()


@torch.no_grad()
def replay(model, tables, cfg, split, device, autocast):
    model.eval()
    hits = torch.zeros((), dtype=torch.int64, device=device)
    loss = 0.
    count = 0
    for rank in range(cfg.world_size):
        (x, t, labels, *extra), expected = tables.split(split, rank, cfg.world_size, torch.device("cpu"))
        for i in range(0, len(labels), cfg.eval_block):
            block = slice(i, i + cfg.eval_block)
            with autocast(cfg, device):
                scores = model(x[block].to(device), t[block].to(device), *(v[block].to(device) for v in extra)).float()
            y = labels[block].to(device)
            hits += (scores.argmax(dim=1) == y).sum()
            loss += F.cross_entropy(scores, y, reduction="sum").item()
            count += len(y)
    if expected != count:
        raise ValueError(f"Incomplete {split} replay")
    correct = hits.item()
    return dict(count=count, hits=correct, accuracy=correct/count, loss=loss/count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.locked
    if args.out.exists():
        raise FileExistsError(args.out)
    lock_sha = digest(root / "lock.json")
    if lock_sha != (root / "lock.sha256").read_text().split()[0]:
        raise ValueError("Locked protocol changed")
    lock = json.loads((root / "lock.json").read_text())
    if socket.gethostname() == lock["host"]:
        raise ValueError("Cross-host replay requires the other host")
    for fname, sha in lock["source_sha256"].items():
        if digest(root / "source" / fname) != sha:
            raise ValueError(f"Cross-host source mismatch: {fname}")
    sys.path.insert(0, str(root / "source"))
    from scaled_model import ScaledNoFo
    from scaled_train import Tables, autocast
    import torch_npu

    torch.set_num_threads(1)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    records = []
    for seed in lock["seeds"]:
        run = root / f"seed_{seed}"
        hashes = json.loads((run / "file_hashes.json").read_text())
        for name, required in hashes.items():
            if digest(run / name) != required:
                raise ValueError(f"Cross-host file mismatch: {run/name}")
        cfg = SimpleNamespace(**json.loads((run / "config.json").read_text()))
        for key in ("data", "terms_cache", "label_cache", "symmetric_companion"):
            if getattr(cfg, key, None):
                setattr(cfg, key, Path(getattr(cfg, key)))
        tables = Tables(cfg)
        original = json.loads((run / "result.json").read_text())
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["epoch"] != original["best_epoch"] or checkpoint["valid"] != original["valid"]:
            raise ValueError("Saved checkpoint selection disagrees with published result")
        model = ScaledNoFo(**checkpoint["model"]).to(device)
        model.load_state_dict(checkpoint["state"], strict=True)
        scores = {split: replay(model, tables, cfg, split, device, autocast) for split in ("valid", "test")}
        delta = {split: scores[split]["hits"] - original[split]["hits"] for split in scores}
        records.append(dict(seed=seed, checkpoint_sha256=hashes["best.pt"], replay=scores,
                            hit_delta=delta, best_epoch=checkpoint["epoch"]))
        print(f"Audited seed {seed} from {lock['host']} on {socket.gethostname()}", flush=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(protocol_sha256=lock_sha, host=socket.gethostname(), source_host=lock["host"],
                       seeds=records), f, indent=2, allow_nan=False)
        f.write("\n")
