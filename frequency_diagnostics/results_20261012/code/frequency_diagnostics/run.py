"""Replay three paired bank controls and save genuine epoch-specific states."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ablations.models import fingerprint, make_reference, make_variant
from ablations.protocol import ROOT, accuracy, save_spectral, seed_all, sha256, write_json

VARIANTS = ('fixed_harmonic', 'frozen_initial', 'learned_initial')
EPOCHS = (1, 25, 50, 100, 200, 500, 1000)


def snapshot(model, directory, name, epoch, kind):
    path = directory / (name + '.npz')
    save_spectral(model, path)
    torch.save({key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
               directory / (name + '.pt'))
    record = {'name': name, 'epoch': epoch, 'kind': kind, 'npz_sha256': sha256(path),
              'checkpoint_sha256': sha256(directory / (name + '.pt'))}
    write_json(directory / (name + '.json'), record)
    return record


def train(model, config, data, split, seed, budget, patience, directory):
    seed_all(seed)
    records = [snapshot(model, directory, 'initial', 0, 'initial')]
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=config['lr'], weight_decay=config['weight_decay'])
    best_loss, wait, best_state = float('inf'), 0, None
    started = time.perf_counter()
    with (directory / 'train.jsonl').open('w') as handle:
        for epoch in range(1, budget + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(*data[:3])
            loss = F.cross_entropy(logits[split[0]], data[3][split[0]])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                logits = model(*data[:3])
                val_loss = F.cross_entropy(logits[split[1]], data[3][split[1]]).item()
                val_acc = accuracy(logits[split[1]], data[3][split[1]])
            if not np.isfinite(val_loss):
                raise FloatingPointError('Nonfinite validation loss')
            handle.write(json.dumps({'epoch': epoch, 'train_loss': loss.item(),
                                     'val_loss': val_loss, 'val_accuracy': val_acc}) + '\n')
            handle.flush()
            if val_loss < best_loss:
                best_loss, best_epoch, best_acc, wait = val_loss, epoch, val_acc, 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                wait += 1
            if epoch in EPOCHS:
                records.append(snapshot(model, directory, f'epoch_{epoch:04d}', epoch, 'intermediate'))
                print(f'EPOCH {directory.parent.name}/{directory.name} epoch={epoch} val={val_acc:.4f}', flush=True)
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    records.append(snapshot(model, directory, 'selected', best_epoch, 'validation_selected'))
    model.eval()
    with torch.no_grad():
        logits = model(*data[:3])[split[2]]
        test_acc = accuracy(logits, data[3][split[2]])
    write_json(directory / 'snapshots.json', {'requested_epochs': list(EPOCHS), 'saved': records,
               'unreached_epochs': [e for e in EPOCHS if e > epoch]})
    return {'status': 'complete', 'best_epoch': best_epoch, 'epochs_ran': epoch,
            'val_loss': best_loss, 'val_accuracy': best_acc, 'test_accuracy': test_acc,
            'test_evaluations': 1, 'training_seed': seed, 'train_seconds': time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--cuda', type=int, default=0)
    args = parser.parse_args()
    source_root, output = (ROOT / args.source_root).resolve(), (ROOT / args.output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        directory = output / dataset
        directory.mkdir(exist_ok=False)
        source = source_root / dataset
        original = json.loads((source / 'manifest.json').read_text())
        assert original['status'] == 'complete' and original['protocol'] == 'controlled'
        assert original['split_seeds'] == list(range(1, 11))
        config = original['config']
        for name in ('models/model_DTGFKAN.py', 'ablations/models.py', 'ablations/protocol.py'):
            assert sha256(ROOT / name) == original['source_sha256'][name], name
        assert sha256(ROOT / 'data' / (dataset + '.pt')) == original['data_sha256']
        manifest = {'dataset': dataset, 'status': 'running', 'config': config,
                    'variants': list(VARIANTS), 'split_seeds': original['split_seeds'],
                    'training_seed_offset': original['training_seed_offset'],
                    'epoch': original['epoch'], 'patience': original['patience'],
                    'prespecified_snapshot_epochs': list(EPOCHS),
                    'source_experiment': str(source), 'original_manifest': original,
                    'runner_sha256': sha256(Path(__file__)), 'torch': torch.__version__,
                    'python': platform.python_version(), 'device': torch.cuda.get_device_name(args.cuda),
                    'checkpoint_rule': 'minimum validation cross entropy',
                    'test_rule': 'once per validation-selected checkpoint; not used by diagnostics'}
        write_json(directory / 'manifest.json', manifest)
        e, u, x, y = torch.load(ROOT / 'data' / (dataset + '.pt'), map_location='cpu')
        y = (y.argmax(1) if y.ndim > 1 and y.shape[1] > 1 else y.reshape(-1)).long()
        device = torch.device(f'cuda:{args.cuda}')
        data = (e.to(device), u.to(device), x.to(device), y.to(device), int(y.max()) + 1)
        rows = []
        for seed in original['split_seeds']:
            with np.load(source / 'splits' / f'split_{seed:02d}' / 'split.npz') as saved:
                split_cpu = tuple(torch.as_tensor(saved[key], dtype=torch.long) for key in ('train', 'valid', 'test'))
            split = tuple(indices.to(device) for indices in split_cpu)
            split_hash = fingerprint(dict(zip(('train', 'valid', 'test'), split_cpu)))
            training_seed = original['training_seed_offset'] + seed
            for variant in VARIANTS:
                run = directory / variant / f'split_{seed:02d}'
                run.mkdir(parents=True, exist_ok=False)
                seed_all(training_seed)
                reference = make_reference(config, data[4], x.shape[1])
                model, metadata = make_variant(reference, config, variant, original['matched_layers'])
                del reference
                write_json(run / 'initialization.json', metadata)
                metrics = train(model.to(device), config, data, split, training_seed,
                                original['epoch'], original['patience'], run)
                row = {'dataset': dataset, 'variant': variant, 'split_seed': seed,
                       'split_sha256': split_hash, **metadata, **metrics}
                write_json(run / 'result.json', row)
                rows.append(row)
                print(f'COMPLETE {dataset} {variant} split={seed} best={row["best_epoch"]} test={100*row["test_accuracy"]:.2f}', flush=True)
                del model
        write_json(directory / 'results.json', rows)
        manifest['status'] = 'complete'
        write_json(directory / 'manifest.json', manifest)
        del data, e, u, x, y, split, split_cpu
        torch.cuda.empty_cache()
        print(f'DATASET_COMPLETE {dataset}', flush=True)


if __name__ == '__main__':
    main()
