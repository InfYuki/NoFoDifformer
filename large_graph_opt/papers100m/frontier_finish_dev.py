"""Finish validation of an already stopped single-host text development run."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from frontier_train import (ArticleInput, FrontierNoFo, TextTables, evaluate, log,
                            model_config, restore_selected, write_json)


def main(folder):
    cfg = json.loads((folder / "config.json").read_text())
    for key in ("out", "data", "terms_cache", "label_cache", "year_cache", "root"):
        cfg[key] = Path(cfg[key])
    args = argparse.Namespace(**cfg)
    epochs = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    if (args.out != folder or args.formal or not args.skip_test or args.seed not in (41, 43)
            or args.language_model != "scibert" or (folder / "result.json").exists()
            or any(r["event"] != "epoch" or r["epoch"] != i or "test" in r
                   for i, r in enumerate(epochs, 1))):
        raise ValueError("Expected an unfinalized validation-only SciBERT log")
    best = max(epochs, key=lambda e: e["valid"]["hits"])
    chosen = best["epoch"]
    if (len(epochs) != min(chosen + args.patience, args.epochs)
            or epochs[-1]["best_epoch"] != chosen):
        raise ValueError("Run did not finish the prescribed schedule")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != args.world_size:
            raise ValueError("Unexpected device count")
        source = args.tokens_sha256
        tables = TextTables(args)
        if args.tokens_sha256 != source:
            raise ValueError("Text cache changed")
        valid = tables.split("valid", rank, world, device)
        with torch.device(device):
            model = FrontierNoFo(**model_config(args), recipe=args.recipe)
        model.raw_encoder = ArticleInput(model.raw_encoder, args)
        model.to(device)
        restore_selected(model, args, rank, world, chosen)
        checked = evaluate(model, valid, args, device)
        if checked["count"] != 125265 or checked["hits"] != best["valid"]["hits"]:
            raise RuntimeError(f"Disagreeing validation hits: {checked} vs {best['valid']}")
        if rank == 0:
            result = dict(event="result", valid=best["valid"], restored_valid=checked, best_epoch=chosen,
                          stop_epoch=len(epochs), peak_allocated_bytes=None,
                          recovery="single-host validation from saved checkpoint after HCCL restore failure")
            log(args, rank, result)
            write_json(folder / "result.json", result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder.resolve())
