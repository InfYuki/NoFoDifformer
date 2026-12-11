"""Calibrate a checkpoint on official validation with priors from training labels only."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from scaled_model import ScaledNoFo
from scaled_train import Tables, autocast
from year_weights import file_digest, rank_train_weights


RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)
CLASSES = 172


def train_prior_bias(data, year_cache, recent_half_life=0.0, label_smoothing=0.0, recent_floor=0.5):
    """Return log(prior_2016_2017 / effective_train_prior) and train-only provenance."""
    data, year_cache = Path(data), Path(year_cache)
    if not math.isfinite(recent_half_life) or recent_half_life < 0 or not 0 <= label_smoothing < 1:
        raise ValueError("Invalid loss weighting or smoothing")
    ids = np.load(data / 'train.npy', allow_pickle=False)
    labels = np.load(data / 'y_train.npy', allow_pickle=False)
    if labels.ndim not in (1, 2) or labels.shape[1:] not in ((), (1,)):
        raise ValueError("Expected one class label for every training paper")
    labels = labels.reshape(-1)
    if labels.shape != ids.shape or labels.dtype.kind not in 'iu' or labels.min() < 0 or labels.max() >= CLASSES:
        raise ValueError("Training IDs and labels must align")
    # This call verifies cache integrity and returns rows sorted by node ID.
    # With floor=1 every known/unknown year has exactly unit weight.
    weights = rank_train_weights(year_cache, data / 'train.npy', 0, 1,
                                 half_life=recent_half_life or 1.0, floor=recent_floor if recent_half_life else 1.0)
    if year_cache.suffix == '.npy':
        years = np.load(year_cache, allow_pickle=False)
    else:
        with np.load(year_cache, allow_pickle=False) as cache:
            years = cache['train_year']
    recent = (years >= 2016) & (years <= 2017)
    if not recent.any():
        raise ValueError("No training nodes published in 2016 or 2017")
    counts = np.bincount(labels[np.argsort(ids)], weights=weights, minlength=CLASSES)
    recent_counts = np.bincount(labels[recent], minlength=CLASSES)
    # Add one observation per class for finite prior odds even with absent classes.
    p_train = (counts + 1.0) / (counts.sum() + CLASSES)
    p_train = (1.0 - label_smoothing) * p_train + label_smoothing / CLASSES
    p_recent = (recent_counts + 1.0) / (recent.sum() + CLASSES)
    audit = dict(train_nodes=len(ids), recent_nodes=int(recent.sum()), years=[2016, 2017],
                 prior_pseudocount=1.0, train_half_life=recent_half_life, label_smoothing=label_smoothing,
                 train_sha256=file_digest(data / 'train.npy'), label_sha256=file_digest(data / 'y_train.npy'),
                 year_sha256=file_digest(year_cache), recent_prior=p_recent.tolist(), effective_train_prior=p_train.tolist())
    return np.log(p_recent / p_train).astype(np.float32), audit


@torch.no_grad()
def replay(model, tables, args, device, bias, world):
    hits = torch.zeros(len(RHOS), dtype=torch.int64, device=device)
    losses = torch.zeros(len(RHOS), dtype=torch.float32, device=device)
    count = 0
    model.eval()
    for rank in range(world):
        (x, terms, y, *extra), n = tables.split('valid', rank, world, torch.device('cpu'))
        for start in range(0, len(y), args.eval_block):
            block = slice(start, start + args.eval_block)
            with autocast(args, device):
                logits = model(x[block].to(device), terms[block].to(device), *(v[block].to(device) for v in extra)).float()
            labels = y[block].to(device)
            for i, rho in enumerate(RHOS):
                corrected = logits if rho == 0 else logits + rho * bias
                hits[i] += (corrected.argmax(1) == labels).sum()
                losses[i] += F.cross_entropy(corrected, labels, reduction='sum')
            count += len(labels)
    if count != n or not torch.isfinite(losses).all().item():
        raise ValueError("Incomplete validation replay or nonfinite logits")
    return [dict(rho=rho, count=count, hits=h, accuracy=h / count, nll=l / count)
            for rho, h, l in zip(RHOS, hits.tolist(), losses.tolist())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--year-cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu', help='cpu or npu:<device index>')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), help='Defaults to the checkpoint training precision')
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    if args.device.startswith('npu'):
        import torch_npu
    device = torch.device(args.device)
    if device.type == 'npu':
        torch.npu.set_device(device)
    cfg = json.loads((args.config or args.checkpoint.with_name('config.json')).read_text(encoding='utf8'))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint['model'].get('temporal_prior') or cfg.get('prior_strength', 0.) > 0:
        parser.error("Checkpoint or training configuration already includes temporal prior calibration")
    config = SimpleNamespace(data=Path(cfg['data']), order=cfg['order'], eval_block=cfg['eval_block'],
                             precision=args.precision or cfg['precision'],
                             terms_cache=Path(cfg['terms_cache']) if cfg.get('terms_cache') else None,
                             symmetric_companion=Path(cfg['symmetric_companion']) if cfg.get('symmetric_companion') else None,
                             label_cache=Path(cfg['label_cache']) if cfg.get('label_cache') else None)
    if bool(cfg.get('year_cache')) != bool(cfg.get('recent_half_life')):
        raise ValueError("Training configuration does not unambiguously identify loss weights")
    bias, audit = train_prior_bias(config.data, args.year_cache, cfg.get('recent_half_life', 0.),
                                  cfg.get('label_smoothing', 0.), cfg.get('recent_floor', 0.5))
    if cfg.get('year_cache') and Path(cfg['year_cache']).exists() and file_digest(cfg['year_cache']) != audit['year_sha256']:
        raise ValueError("Supplied year cache differs from the cache used during training")
    model = ScaledNoFo(**checkpoint['model']).to(device)
    model.load_state_dict(checkpoint['state'], strict=True)
    tables = Tables(config)
    world = int(cfg['world_size'])
    scores = replay(model, tables, config, device, torch.from_numpy(bias).to(device), world)
    best = max(scores, key=lambda v: v['hits'])  # Ascending rho; ties choose the smallest correction.
    reference = checkpoint['valid']
    if reference['count'] != scores[0]['count']:
        raise ValueError("Validation node count differs from checkpoint")
    delta = scores[0]['hits'] - reference['hits']
    result = dict(checkpoint_epoch=checkpoint['epoch'], checkpoint_sha256=file_digest(args.checkpoint),
                  precision=config.precision, device=str(device), world_partitions=world, eval_block=config.eval_block,
                  recorded_valid=reference, zero_rho_hit_delta=delta, baseline_reproduced=(delta == 0),
                  scores=scores, validation_best=best, lock_candidate_rho=best['rho'] if delta == 0 else None,
                  bias=bias.tolist(), prior=audit, tie_break='smallest rho', split='valid')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(zero_rho_hit_delta=delta, validation_best=best, lock_candidate_rho=result['lock_candidate_rho'])))


if __name__ == '__main__':
    main()
