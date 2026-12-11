"""Freeze a validation-selected training configuration or run one of its official seeds."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, content):
    with path.open("x", encoding="utf8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(args):
    ref = args.reference.resolve()
    cfg = json.loads((ref / "config.json").read_text())
    result = json.loads((ref / "result.json").read_text())
    if (not cfg["skip_test"] or "test" in result or cfg["bench_steps"] or
            cfg["backend"] != "hccl" or cfg["world_size"] != 8):
        raise ValueError("Expected a completed eight-rank validation-only training run")
    companion = args.confirmation.resolve()
    second_cfg = json.loads((companion / "config.json").read_text())
    second_result = json.loads((companion / "result.json").read_text())
    compared = lambda settings: {k: v for k, v in settings.items() if k not in ("out", "seed")}
    if ({cfg["seed"], second_cfg["seed"]} != {41, 43} or "test" in second_result or
            compared(cfg) != compared(second_cfg)):
        raise ValueError("Expected paired validation-only calibration seeds with identical settings")
    audited = json.loads(args.audit.read_text())
    for key in ("terms_cache", "label_cache", "symmetric_companion"):
        if cfg.get(key):
            for name in ("terms.npy", "ids.npy", "metadata.json"):
                if str(Path(cfg[key]) / name) not in audited:
                    raise ValueError(f"Missing input audit for {cfg[key]}/{name}")
    if cfg.get("year_cache") and cfg["year_cache"] not in audited:
        raise ValueError("Missing training-year audit")
    if str(Path(cfg["data"]) / "x.npy") not in audited:
        raise ValueError("Missing raw feature audit")
    params = cfg.copy()
    for key in ("architecture", "optimizer", "parameters", "train_nodes", "world_size",
                "graph_roles", "label_input", "temporal_prior", "out", "seed", "skip_test"):
        params.pop(key, None)
    origin = ref.with_name(ref.name + "_source")
    if not (origin / "SHA256SUMS").is_file():
        raise ValueError("Missing original validation-run source manifest")
    hashes = {entry.name: file_hash(entry) for entry in origin.glob("*.py")}
    second_origin = companion.with_name(companion.name + "_source")
    for name in ("scaled_train.py", "scaled_model.py", "temporal_prior.py", "year_weights.py"):
        if name in hashes and file_hash(second_origin / name) != hashes[name]:
            raise ValueError(f"Different validation-seed source files: {name}")
    for line in (origin / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashes[Path(name).name] != expected:
            raise ValueError(f"Validation-run source no longer matches its manifest: {name}")
    args.out.mkdir(parents=True, exist_ok=False)
    frozen = args.out / "source"
    frozen.mkdir()
    for name in hashes:
        shutil.copyfile(origin / name, frozen / name)
    lock = dict(locked_at=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
                decision=args.basis, validation_run=str(ref), validation_result=result,
                validation_confirmation_run=str(companion), validation_confirmation_result=second_result,
                validation_mean=(result["valid"]["accuracy"] + second_result["valid"]["accuracy"]) / 2,
                reference_config_sha256=file_hash(ref / "config.json"), source_sha256=hashes,
                audited_input_and_source_sha256=audited, training_cli=params,
                ranks=8, logical_devices=list(range(8)), seeds=[0, 1, 2],
                checkpoint_selection="maximum official validation hits; earliest checkpoint on ties",
                epoch_budget=cfg["epochs"], early_stopping_patience=cfg["patience"],
                model_parameters=cfg["parameters"], test_evaluations_per_seed=1)
    write(args.out / "lock.json", lock)
    (args.out / "lock.sha256").write_text(file_hash(args.out / "lock.json") + "  lock.json\n")
    print(f"Locked {args.out} at {lock['locked_at']}", flush=True)


def train(args):
    root = args.out.resolve()
    path = root / "lock.json"
    if file_hash(path) != (root / "lock.sha256").read_text().split()[0]:
        raise ValueError("Protocol lock changed")
    lock = json.loads(path.read_text())
    if args.seed not in lock["seeds"] or socket.gethostname() != lock["host"]:
        raise ValueError("Unexpected run seed or host")
    for name, required in lock["source_sha256"].items():
        if file_hash(root / "source" / name) != required:
            raise ValueError(f"Frozen source changed: {name}")
    run = root / f"seed_{args.seed}"
    if run.exists():
        raise FileExistsError(run)
    command = ["torchrun", "--standalone", "--nnodes=1", f"--nproc-per-node={lock['ranks']}",
               str(root / "source" / "scaled_train.py"), "--out", str(run), "--seed", str(args.seed)]
    for key, value in lock["training_cli"].items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            command.append(flag)
        elif value is not None and value is not False:
            command.extend([flag, str(value)])
    subprocess.run(command, check=True)
    result = json.loads((run / "result.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    if (result["test"]["count"] != 214338 or result["valid"]["count"] != 125265 or
            cfg["parameters"] != lock["model_parameters"] or cfg["skip_test"]):
        raise ValueError("Official sample counts, parameter count or evaluation mode changed")
    write(run / "file_hashes.json", {n: file_hash(run / n) for n in
                                      ("best.pt", "config.json", "events.jsonl", "result.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    create = sub.add_parser("freeze")
    for name in ("reference", "confirmation", "audit", "out"):
        create.add_argument("--" + name, required=True, type=Path)
    create.add_argument("--basis", required=True)
    execute = sub.add_parser("train")
    execute.add_argument("--out", type=Path, required=True)
    execute.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    freeze(args) if args.operation == "freeze" else train(args)
