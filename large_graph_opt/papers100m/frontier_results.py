"""Validate full records and lock a recipe using development evidence only."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev

from verify_scaled_runs import TRAIN, VALID, read_run, metric


def checked_run(folder, formal):
    row, recipe = read_run(folder, held_out=formal)
    config = json.loads((folder / "config.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    records = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    epochs = records[:-1]
    if (config["formal"] != formal or config["architecture"] != "FrontierNoFo"
            or config["seed"] not in ((0, 1, 2) if formal else (41, 43))
            or config["out"].split("/")[-1] != folder.name or result["event"] != "result"):
        raise ValueError(f"Wrong run type in {folder}")
    if not formal and any("test" in e for e in records):
        raise ValueError(f"Unexpected development test metric in {folder}")
    if (metric(result["restored_valid"], VALID) != row["validation_percent"]
            or result["restored_valid"]["hits"] != row["validation_hits"]):
        raise ValueError(f"Validation changed after restoring {folder}")
    steps = math.ceil(TRAIN / (config["world_size"] * config["batch_size"]))
    best_epoch, hits = 0, -1
    for epoch, event in enumerate(epochs, 1):
        if event["valid"]["hits"] > hits:
            hits, best_epoch = event["valid"]["hits"], epoch
        terminal = epoch == config["epochs"] or epoch - best_epoch >= config["patience"]
        if (event["event"] != "epoch" or event["best_epoch"] != best_epoch
                or event["optimizer_steps"] != steps or terminal != (epoch == len(epochs))):
            raise ValueError(f"Incorrect update budget or selection at epoch {epoch} in {folder}")
    digest, path = (folder / "checkpoint.sha256").read_text().strip().split(maxsplit=1)
    if len(bytes.fromhex(digest)) != 32 or path != config["out"] + "/best.pt":
        raise ValueError(f"Malformed weight manifest in {folder}")
    row.update(host=folder.parent.name, checkpoint=path, checkpoint_sha256=digest,
               train_seconds=sum(e["train_seconds"] for e in epochs),
               peak_allocated_bytes=result["peak_allocated_bytes"])
    recipe.pop("formal")
    return row, recipe


def collect(folders, formal):
    jobs = defaultdict(dict)
    for folder in folders:
        row, recipe = checked_run(folder, formal)
        key = json.dumps(recipe, sort_keys=True)
        seed = row["seed"]
        if seed in jobs[key]:
            raise ValueError(f"Duplicate seed for {folder}")
        jobs[key][seed] = row
    summaries = []
    for key, by_seed in jobs.items():
        if set(by_seed) != ({0, 1, 2} if formal else {41, 43}):
            raise ValueError(f"Incomplete seed set for {next(iter(by_seed.values()))['run']}")
        rows = [by_seed[seed] for seed in sorted(by_seed)]
        summary = dict(config=json.loads(key), seeds=rows)
        for split in (("validation", "test") if formal else ("validation",)):
            scores = [row[split + "_percent"] for row in rows]
            summary[split] = dict(mean=mean(scores), sample_std=stdev(scores))
        summaries.append(summary)
    return sorted(summaries, key=lambda s: (-sum(r["validation_hits"] for r in s["seeds"]),
                                            s["config"]["parameters"]))


def lock_structure(folders):
    summaries = collect(folders, False)
    if len(summaries) != 4 or {s["config"]["recipe"] for s in summaries} != {"base", "spectral", "llm", "joint"}:
        raise ValueError("Expected four matched architecture variants")
    recipes = [{key: value for key, value in s["config"].items()
                if key not in ("recipe", "bank_init", "parameters")} for s in summaries]
    if any(cfg != recipes[0] for cfg in recipes):
        raise ValueError("Architectural comparisons changed a common hyperparameter")
    chosen = next(s for s in summaries if s["config"]["recipe"] != "base")
    return dict(selected=chosen["config"]["recipe"], candidates=summaries)


def lock_text(folders):
    """Choose by validation once all planned text settings are present."""
    summaries = collect(folders, False)
    crossed = set()
    root = Path(folders[0]).parents[1]
    for s in summaries:
        cfg = s["config"]
        length, encoder = cfg["token_length"], cfg["language_model"]
        if length not in (40, 192, 320) or encoder not in ("scibert", "wordpiece"):
            raise ValueError("Unrecognized text input")
        if cfg["recipe"] != "base" or cfg["width"] != 384 or cfg["depth"] != 3:
            raise ValueError("Expected the S graph backbone")
        for row in s["seeds"]:
            verified = json.loads((root / row["host"] / f"wp{length}_verified.json").read_text())
            if (verified["meta"]["tokens_sha256"] != cfg["tokens_sha256"]
                    or not verified["meta"].get("removed_category_pattern")):
                raise ValueError("Mismatch with the independently checked text cache")
        crossed.add((length, encoder))
    if len(crossed) != 6 or len(summaries) != 6:
        raise ValueError("Missing wordpiece/SciBERT x 40/192/320 development runs")
    return dict(selected=summaries[0]["config"], candidates=summaries)


def check_locked(folders, selection):
    """Check all settings except seeds, run directories and the formal test switch."""
    summaries = collect(folders, True)
    cfg = selection["selected"]
    if isinstance(cfg, str):
        (cfg,) = [s["config"] for s in selection["candidates"] if s["config"]["recipe"] == cfg]
    if len(summaries) != 1 or summaries[0]["config"] != cfg:
        raise ValueError("Formal configuration differs from development selection")
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "lock-text", "dev", "formal"))
    parser.add_argument("--selection", type=Path, help="Verify formal results against the JSON selection")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.selection is not None:
        if args.mode != "formal":
            parser.error("--selection requires formal runs")
        result = check_locked(args.runs, json.loads(args.selection.read_text(encoding="utf-8")))
    elif args.mode in ("lock", "lock-text"):
        result = (lock_structure if args.mode == "lock" else lock_text)(args.runs)
    else:
        result = collect(args.runs, args.mode == "formal")
    print(json.dumps(result, indent=2, allow_nan=False))
