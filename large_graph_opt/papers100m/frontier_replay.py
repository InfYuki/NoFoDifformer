"""Validation-only trend selection, followed by an optional fixed formal replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from frontier_results import checked_run


def select(records):
    records = sorted(records, key=lambda row: row["seed"])
    if ([r["seed"] for r in records] != [41, 43]
            or records[0]["config"] != records[1]["config"]
            or records[0]["bias_sha256"] != records[1]["bias_sha256"]):
        raise ValueError("Expected two matched development runs")
    choices = []
    for row in records:
        if (row["split"] != "valid" or row["count"] != 125265
                or row["strengths"] != [0, .5, 1, 1.5] or len(row["hits"]) != 4
                or row["hits"][0] != row["expected_hits"]
                or any(not 0 <= h <= 125265 for h in row["hits"])):
            raise ValueError("Invalid development replay")
    for i, strength in enumerate(records[0]["strengths"]):
        delta = [row["hits"][i] - row["hits"][0] for row in records]
        if not strength or (min(delta) > 0 and mean(delta) * 100 / 125265 >= .05):
            choices.append((sum(delta), -strength))
    return dict(strength=-max(choices)[1], config=records[0]["config"],
                bias_sha256=records[0]["bias_sha256"], development=records)


def replay(folder, selection):
    import torch
    import torch_npu
    import torch.distributed as dist
    from frontier_train import model_config, restore_selected
    from frontier_inputs import TextTables, ArticleInput
    from frontier_model import FrontierNoFo
    from frontier_trend import trend_bias
    from scaled_train import autocast, global_sum, write_json

    formal = selection is not None
    row, config = checked_run(folder, formal)
    args = argparse.Namespace(**json.loads((folder / "config.json").read_text()))
    for key in ("root", "data", "terms_cache", "label_cache", "year_cache", "out"):
        setattr(args, key, Path(getattr(args, key)))
    if args.out != folder or not args.text_cache:
        raise ValueError("Expected an original external-input run directory")
    split = "test" if formal else "valid"
    expected = row["test_hits" if formal else "validation_hits"]
    target = folder / ("trend_" + split + ".json")
    offset = trend_bias(args.data, args.year_cache)
    digest = hashlib.sha256(offset.tobytes()).hexdigest()
    if formal:
        if (selection != select(selection["development"]) or config != selection["config"]
                or digest != selection["bias_sha256"] or selection["strength"] <= 0):
            raise ValueError("A nonzero validation-selected trend is required for a formal replay")
    strengths = [0, selection["strength"]] if formal else [0, .5, 1, 1.5]
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != args.world_size:
            raise ValueError("Use the same world size as the original training run")
        with torch.no_grad():
            tables = TextTables(args)
            if args.tokens_sha256 != config["tokens_sha256"]:
                raise ValueError("Unexpected token inputs")
            with torch.device(device):
                model = FrontierNoFo(**model_config(args), recipe=args.recipe)
            model.raw_encoder = ArticleInput(model.raw_encoder, args)
            model.to(device).eval()
            restore_selected(model, args, rank, world, row["best_epoch"])
            shifts = torch.tensor(strengths, device=device)[:, None, None] * torch.from_numpy(offset).to(device)

            def count_hits(name, expected_size, baseline):
                (x, terms, y, *labels), count = tables.split(name, rank, world, device)
                hits = torch.zeros(len(strengths), device=device, dtype=torch.int64)
                for start in range(0, len(y), args.eval_block):
                    block = slice(start, start + args.eval_block)
                    with autocast(args, device):
                        logits = model(x[block], terms[block], *(v[block] for v in labels)).float()
                    hits += ((logits + shifts).argmax(-1) == y[block]).sum(-1)
                values = global_sum(torch.cat((hits, hits.new_tensor([len(y)])))).tolist()
                if values[0] != baseline or values[-1] != count or count != expected_size:
                    raise ValueError(f"Replay failed for {name}: {values}, expected {baseline}/{expected_size}")
                return values

            validation = count_hits("valid", 125265, row["validation_hits"])
            values = count_hits("test", 214338, expected) if formal else validation
            n = values[-1]
            if rank == 0:
                result = dict(seed=args.seed, split=split, config=config, bias_sha256=digest,
                              strengths=strengths, hits=values[:-1], count=n, expected_hits=expected,
                              run=folder.name, checkpoint_sha256=row["checkpoint_sha256"])
                if formal:
                    result.update(validation_hits=validation[:-1], validation_count=validation[-1])
                if target.exists() and json.loads(target.read_text()) != result:
                    raise FileExistsError(target)
                write_json(target, result)
                print(json.dumps(dict(run=folder.name, strengths=strengths, hits=values[:-1], n=n)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "replay"))
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--lock", type=Path, help="Only for the locked formal replay")
    a = p.parse_args()
    if a.action == "select" and len(a.paths) == 2 and not a.lock:
        print(json.dumps(select([json.loads(path.read_text()) for path in a.paths]), indent=2))
    elif a.action == "replay" and len(a.paths) == 1:
        replay(a.paths[0].resolve(), json.loads(a.lock.read_text()) if a.lock else None)
    else:
        p.error("Provide two development JSON files for selection, or a single directory to replay.")
