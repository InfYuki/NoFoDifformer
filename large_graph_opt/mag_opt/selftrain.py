"""One round of confidence-gated, two-teacher transductive MAG distillation."""

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.mag_opt import train as base


def fingerprint_tensor(tensor):
    array = tensor.detach().contiguous().cpu().numpy()
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def current_identity(args, feat, cfg):
    model = base.model_module()
    return dict(cache_metadata_sha256=base.digest(args.cache / "metadata.json"),
                feature_metadata_sha256=base.digest(args.features / "metadata.json"),
                model_sha256=base.digest(Path(model.__file__)), trainer_sha256=base.digest(Path(base.__file__)),
                encoder_sha256=base.digest(Path(inspect.getfile(model.MultiLayerParamNonHarmonicEncoding))),
                graph=feat["graph"], tokens=cfg["tokens"], cheb_order=cfg["cheb_order"])


def load_teacher_records(args, feat):
    records = []
    lock = base.read_json(args.teacher_lock)["checkpoints"] if args.teacher_lock else None
    for run in args.teachers:
        files = base.fingerprints(run)
        cfg = base.read_json(run / "config.json")
        result = base.read_json(run / "result.json")
        identity = base.read_json(run / "inputs.json")
        if cfg["spectrum"] != "learned" or "distillation" in cfg:
            raise ValueError("Expected two original supervised learned-spectrum teachers")
        if identity != current_identity(args, feat, cfg):
            raise ValueError(f"Teacher source or feature provenance mismatch at {run}")
        if lock is not None and sum(e["files"] == files for e in lock) != 1:
            raise ValueError(f"Teacher {run} differs from the supplied lock")
        records.append(dict(run=run.name, seed=cfg["seed"], files=files, config=cfg,
                            inputs=identity, best_epoch=result["epoch_best"]))
    a, b = records
    a_protocol = {k: v for k, v in a["config"].items() if k != "seed"}
    b_protocol = {k: v for k, v in b["config"].items() if k != "seed"}
    if (a["seed"] == b["seed"] or a["files"]["best.pt"] == b["files"]["best.pt"]
            or a["inputs"] != b["inputs"] or a_protocol != b_protocol):
        raise ValueError("Teachers must be distinct seeds from the same supervised training protocol")
    return records


def teacher_models(args, records, data, feat, device):
    teachers = []
    for path, record in zip(args.teachers, records):
        cfg = record["config"]
        model = base.build(cfg, data, feat, device)
        ckpt = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if (ckpt["config"] != cfg or ckpt["epoch"] != record["best_epoch"]
                or base.digest(path / "best.pt") != record["files"]["best.pt"]):
            raise ValueError(f"Teacher checkpoint changed or has incompatible contents at {path}")
        model.load_state_dict(ckpt["state"])
        teachers.append(model.eval().requires_grad_(False))
    return teachers


@torch.no_grad()
def pseudo_labels(args, teachers, tables, train_ids, cfg):
    n = tables[0].shape[0]
    mask = np.ones(n, dtype=bool)
    mask[train_ids.cpu().numpy()] = False
    candidates = torch.from_numpy(np.flatnonzero(mask)).to(train_ids.device)
    kept, soft = [], []
    hist = np.zeros(10, np.int64)
    for ids in candidates.split(cfg["batch_size"]):
        logits = [base.forward(net, tables, ids, cfg) for net in teachers]
        confidence = ((logits[0].softmax(1) + logits[1].softmax(1)) * .5).amax(1)
        values = confidence.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite teacher ensemble predictions")
        hist += np.histogram(values, bins=np.linspace(0., 1., 11))[0]
        positions = torch.from_numpy(np.flatnonzero(values >= args.confidence)).to(train_ids.device)
        if len(positions):
            kept.append(ids.index_select(0, positions))
            pair = [(x.index_select(0, positions) / args.temperature).softmax(1) for x in logits]
            soft.append((pair[0] + pair[1]) * .5)
    if not kept:
        raise ValueError(f"No unlabeled paper passed confidence {args.confidence}")
    rows, probs = torch.cat(kept), torch.cat(soft)
    if not torch.isfinite(probs).all().item():
        raise FloatingPointError("Nonfinite pseudo-label distributions")
    audit = dict(candidate_definition="All paper IDs outside official train (includes validation and test "
                                      "papers used transductively without their labels)",
                 candidates=len(candidates), accepted=len(rows), coverage=len(rows) / len(candidates),
                 confidence_threshold=args.confidence, temperature=args.temperature, kd_weight=args.weight,
                 confidence_rule="max class of arithmetic mean of both teachers' softmax(logits) at T=1",
                 target_rule="Arithmetic mean of softmax(teacher_logits/T) for two frozen teachers",
                 kd_rule="KL(target || softmax(student_logits/T)) times T squared",
                 confidence_histogram_edges=np.linspace(0., 1., 11).tolist(),
                 confidence_histogram_counts=hist.tolist(), training_ids_sha256=fingerprint_tensor(train_ids),
                 candidate_ids_sha256=fingerprint_tensor(candidates), accepted_ids_sha256=fingerprint_tensor(rows),
                 target_fp32_sha256=fingerprint_tensor(probs), true_label_source="y_train.npy",
                 selection_label_source="y_valid.npy; model selection only")
    return rows, probs, audit


def fit(args, cfg, student, tables, training, validation, pseudo, audit, identity, device):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "pseudo_audit.json", audit)
    cfg["distillation"]["audit_sha256"] = base.digest(out / "pseudo_audit.json")
    base.write_json(out / "config.json", cfg)
    # The base replay routine verifies architecture, encoder, features and its
    # own implementation here. The locked config separately binds this trainer.
    base.write_json(out / "inputs.json", identity)
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rows, labels = training
    pseudo_rows, targets = pseudo
    batch = cfg["batch_size"]
    nsteps = math.ceil(len(rows) / batch)
    shuffle = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    fields = ["epoch", "optimizer_steps", "lr", "train_count", "train_loss", "pseudo_count", "kd_loss",
              "valid_loss", "valid_hits", "valid_count", "valid_accuracy", "seconds", "elapsed_seconds"]
    start = time.monotonic()
    best_hits, best_epoch, steps = -1, 0, 0
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            student.train()
            lr = base.epoch_lr(cfg, epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            order = torch.randperm(len(rows), generator=shuffle).to(device)
            pseudo_order = torch.randperm(len(pseudo_rows), generator=shuffle).to(device)
            ce_sum = torch.zeros((), device=device)
            kd_sum = torch.zeros((), device=device)
            for index, pos in enumerate(order.split(batch)):
                # Each official train and accepted pseudo row occurs exactly
                # once per epoch; balance the pseudo count over supervised steps.
                left = index * len(pseudo_rows) // nsteps
                right = (index + 1) * len(pseudo_rows) // nsteps
                pp = pseudo_order[left:right]
                true_ids = rows.index_select(0, pos)
                ids = torch.cat((true_ids, pseudo_rows.index_select(0, pp))) if len(pp) else true_ids
                optimizer.zero_grad(set_to_none=True)
                logits = base.forward(student, tables, ids, cfg)
                ce = F.cross_entropy(logits[:len(pos)], labels.index_select(0, pos),
                                     label_smoothing=cfg["label_smoothing"])
                loss = ce
                if len(pp):
                    log_probs = F.log_softmax(logits[len(pos):] / args.temperature, dim=1)
                    kd = F.kl_div(log_probs, targets.index_select(0, pp), reduction="sum") * args.temperature**2
                    loss = ce + args.weight * kd * (nsteps / len(pseudo_rows))
                    kd_sum += kd.detach()
                ce_sum += ce.detach() * len(pos)
                loss.backward()
                if steps == 0:
                    grads = {k: float(p.grad.detach().float().norm().item()) for k, p in student.named_parameters()
                             if p.grad is not None}
                    base.write_json(out / "first_step_gradients.json", grads)
                optimizer.step()
                steps += 1
            ce_loss = ce_sum.item() / len(rows)
            kd_loss = kd_sum.item() / len(pseudo_rows)
            if not (math.isfinite(ce_loss) and math.isfinite(kd_loss)):
                raise FloatingPointError("Nonfinite supervised or distillation loss")
            val, preds = base.evaluate(student, tables, validation, cfg)
            if val["hits"] > best_hits:
                best_hits, best_epoch = val["hits"], epoch
                tmp = out / "best.pt.tmp"
                state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
                torch.save(dict(state=state, epoch=epoch, valid=val, config=cfg), tmp)
                os.replace(tmp, out / "best.pt")
                base.save_predictions(out / "valid_predictions.npy", preds)
            now = time.monotonic()
            row = dict(epoch=epoch, optimizer_steps=steps, lr=lr, train_count=len(rows), train_loss=ce_loss,
                       pseudo_count=len(pseudo_rows), kd_loss=kd_loss, valid_loss=val["loss"],
                       valid_hits=val["hits"], valid_count=val["count"], valid_accuracy=val["accuracy"],
                       seconds=now-tick, elapsed_seconds=now-start)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(seed=cfg["seed"], family=cfg["family"], spectrum=cfg["spectrum"], epochs=epoch,
                  epoch_best=best_epoch, validation_hits=best_hits, validation_count=val["count"],
                  validation=best_hits / val["count"], selection="largest validation hits; earliest tied epoch",
                  optimizer_steps=steps, train_count=len(rows), elapsed_seconds=now-start, device=str(device),
                  parameters=sum(p.numel() for p in student.parameters() if p.requires_grad),
                  resident_feature_bytes=sum(t.numel()*t.element_size() for t in tables if t is not None),
                  pseudo_count=len(pseudo_rows), pseudo_coverage=audit["coverage"], kd_weight=args.weight,
                  torch_version=str(torch.__version__), **base.memory(device))
    base.write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if (not 0 <= args.confidence <= 1 or not 0 < args.weight < math.inf or not 0 < args.temperature < math.inf
            or not 0 <= args.seed < 2**32 or min(args.epochs, args.patience) < 1 or not 0 < args.lr < math.inf):
        raise ValueError("Invalid seed, training budget, confidence, learning rate, KD weight or temperature")
    data, feat = base.read_metadata(args)
    records = load_teacher_records(args, feat)
    cfg = {**records[0]["config"], "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
           "lr": args.lr, "warmup_epochs": 0}
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("Batch size must be positive")
        cfg["batch_size"] = args.batch_size
    cfg["distillation"] = dict(script_sha256=base.digest(Path(__file__)), init=args.init, confidence=args.confidence,
                               temperature=args.temperature, weight=args.weight,
                               teacher_fingerprints=[{k: r[k] for k in ("run","files","seed")} for r in records],
                               teacher_lock_sha256=base.digest(args.teacher_lock) if args.teacher_lock else None)
    device = base.device_setup(args.device, cfg["seed"])
    tables = base.load_tables(args, cfg, data, feat, device)
    training = base.load_split(args, "train", data, device)
    teachers = teacher_models(args, records, data, feat, device)
    rows, probs, audit = pseudo_labels(args, teachers, tables, training[0], cfg)
    base.device_setup(args.device, cfg["seed"])
    student = base.build(cfg, data, feat, device)
    if args.init != "fresh":
        student.load_state_dict(teachers[0 if args.init == "teacher-a" else 1].state_dict())
    del teachers
    validation = base.load_split(args, "valid", data, device)
    return fit(args, cfg, student, tables, training, validation, (rows, probs), audit, records[0]["inputs"], device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--teachers", nargs=2, type=Path, required=True)
    p.add_argument("--teacher-lock", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, default=.0004)
    p.add_argument("--confidence", type=float, default=.6)
    p.add_argument("--weight", type=float, default=.3)
    p.add_argument("--temperature", type=float, default=2.)
    p.add_argument("--init", choices=("teacher-a", "teacher-b", "fresh"), default="teacher-a")
    run(p.parse_args())


if __name__ == "__main__":
    main()
