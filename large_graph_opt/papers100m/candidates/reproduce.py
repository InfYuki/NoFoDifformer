"""Prepare data, reproduce a locked candidate or identify retained best checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ARCHIVE_SHA256 = 'ba0b0453af3808326cd1aa14e10c01fdc20a17dced9228b91dc5087020041596'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def settings(variant):
    config = json.loads((HERE / (variant + '.json')).read_text(encoding='utf8'))
    for name, expected in config['source_sha256_lf'].items():
        content = (CODE / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'{name} differs from the locked source')
    return config


def call(cmd, dry=False):
    cmd = [str(x) for x in cmd]
    print(shlex.join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def prepare_data(args):
    from sys import path
    path.insert(0, str(CODE))
    from prepare import extract
    root = args.root
    archive = args.archive or root / 'papers100M-bin.zip'
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError('Official archive checksum mismatch')
    data = root / 'papers100m_cheb2'
    call([sys.executable, CODE / 'prepare.py', '--archive', archive, '--out', data, '--order', 2])
    call([sys.executable, CODE / 'compact_terms.py', '--archive', archive, '--data', data,
          '--out', root / 'papers100m_selected_cheb12', '--order', 12])
    if not year_cache(root).is_file():
        call([sys.executable, CODE / 'year_weights.py', '--source', archive,
              '--train-ids', data / 'train.npy', '--out', year_cache(root)])
    if args.variant == 'label':
        output = root / 'papers100m_label_loo2'
        if not (output / 'metadata.json').is_file():
            with TemporaryDirectory(prefix='label-edge-', dir=root) as folder:
                work = Path(folder)
                with ZipFile(archive) as outer:
                    extract(outer, 'raw/data.npz', work / 'data.npz')
                with ZipFile(work / 'data.npz') as inner:
                    extract(inner, 'edge_index.npy', work / 'edge.npy')
                (work / 'data.npz').unlink()
                call([sys.executable, CODE / 'label_terms.py', '--data', data,
                      '--edge', work / 'edge.npy', '--out', output])


def year_cache(root):
    legacy = root / 'papers100m_train_year' / 'years.npy'
    return legacy if legacy.is_file() else root / 'papers100m_train_year' / 'train_years.npz'


def train(args):
    cfg = settings(args.variant)
    opt = cfg['train_args']
    for seed in ([args.seed] if args.seed is not None else [row['seed'] for row in cfg['reference']]):
        run = args.out / args.variant / ('seed_' + str(seed))
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               '--nproc-per-node=' + str(cfg['ranks']), CODE / 'scaled_train.py',
               '--data', args.root / 'papers100m_cheb2', '--terms-cache', args.root / 'papers100m_selected_cheb12',
               '--year-cache', year_cache(args.root), '--seed', seed, '--out', run]
        if cfg['label_input']:
            cmd.extend(['--label-cache', args.root / 'papers100m_label_loo2'])
        for name, value in opt.items():
            flag = '--' + name.replace('_', '-')
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
            else:
                cmd.extend([flag, value])
        if not args.dry_run and run.exists():
            raise FileExistsError(run)
        call(cmd, dry=args.dry_run)
        if not args.dry_run:
            log = json.loads((run / 'result.json').read_text())
            actual = json.loads((run / 'config.json').read_text())
            if (actual['parameters'] != cfg['parameters'] or actual['train_nodes'] != cfg['counts']['train']
                    or any(log[s]['count'] != cfg['counts'][s] for s in ('valid', 'test'))):
                raise ValueError('Model parameter count or official split count mismatch')
            print(f"seed {seed}: best epoch {log['best_epoch']}, test {log['test']['hits']}/{log['test']['count']}")


def verify_weights(root):
    expected = {}
    for variant in ('feature', 'label'):
        for row in settings(variant)['reference']:
            expected[row['checkpoint_sha256']] = f"{variant}/seed_{row['seed']}"
    found = set()
    for file in sorted(root.rglob('best.pt')):
        sha = digest(file)
        if sha in expected:
            print(expected[sha], sha, file.relative_to(root))
            found.add(sha)
    if found != set(expected):
        raise SystemExit('Missing reference checkpoints: ' + ', '.join(expected[key] for key in expected.keys() - found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    fit = sub.add_parser('train')
    check = sub.add_parser('verify-weights')
    for p in (prep, fit):
        p.add_argument('variant', choices=('feature', 'label'))
        p.add_argument('--data-root', dest='root', type=Path, default=os.getenv('DATA_ROOT'),
                       required=not os.getenv('DATA_ROOT'))
    prep.add_argument('--archive', type=Path)
    fit.add_argument('--out', type=Path, default=os.getenv('OUT'), required=not os.getenv('OUT'))
    fit.add_argument('--seed', choices=(0, 1, 2), type=int)
    fit.add_argument('--dry-run', action='store_true')
    check.add_argument('weights_root', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare_data(args)
    elif args.mode == 'train':
        train(args)
    else:
        verify_weights(args.weights_root)


if __name__ == '__main__':
    main()
