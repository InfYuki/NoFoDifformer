"""Archive complete search/controlled metadata, without large checkpoints."""
import argparse
import hashlib
import json
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

DATASETS = ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas')


def ready(root, analysis_root):
    for dataset in DATASETS:
        directory = root / 'runs/nofo_optuna' / dataset
        if not (directory / 'summary.json').is_file():
            return False
        for seed in range(1, 11):
            split = directory / f'split_{seed:02d}'
            if not (split / 'selected_result.json').is_file():
                return False
            rows = [json.loads(line) for line in (split / 'search_trials.jsonl').read_text().splitlines()]
            if len(rows) != 24 or any(row['status'] != 'complete' for row in rows):
                raise ValueError(f'Invalid completed search: {split}')
    return (analysis_root / 'controlled_scan/results.json').is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--analysis-root', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    analysis_root = args.analysis_root.resolve()
    while not ready(root, analysis_root):
        if not args.wait:
            raise SystemExit('Experiments are not complete')
        time.sleep(30)
    report = json.loads((analysis_root / 'input_audit.json').read_text())
    if report['status'] != 'passed':
        raise ValueError('Input audit failed')
    target = analysis_root / 'complete_metadata.tar.gz'
    if target.exists():
        raise FileExistsError(target)
    files = []
    with tarfile.open(str(target), 'w:gz') as archive:
        for dataset in DATASETS:
            directory = root / 'runs/nofo_optuna' / dataset
            for path in sorted(directory.rglob('*')):
                if path.is_file() and path.suffix in ('.json', '.jsonl', '.npz'):
                    name = str(Path('search_records') / dataset / path.relative_to(directory))
                    archive.add(str(path), arcname=name)
                    files.append(name)
        directory = analysis_root / 'controlled_scan'
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.jsonl', '.npz'):
                name = str(Path('controlled_scan') / path.relative_to(directory))
                archive.add(str(path), arcname=name)
                files.append(name)
        for path in sorted(analysis_root.glob('*')):
            if path.is_file() and path.suffix in ('.json', '.log'):
                name = str(Path('provenance') / path.name)
                archive.add(str(path), arcname=name)
                files.append(name)
        sources = ['scripts/tune_nofo.py', 'scripts/run_dataset_optuna.sh',
                   'models/model_DTGFKAN.py', 'utils.py', 'ablations/models.py',
                   'ablations/protocol.py', 'hyperparameters/controlled_sensitivity.py',
                   'hyperparameters/audit_data.py', 'hyperparameters/collect_records.py']
        for name in sources:
            archive.add(str(root / name), arcname='server_source/' + name)
            files.append('server_source/' + name)
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    inventory = {'archive': target.name, 'sha256': digest.hexdigest(),
                 'bytes': target.stat().st_size, 'files': files,
                 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                 'search_trials': 1440, 'search_selected_splits': 60,
                 'large_checkpoints_included': False}
    (analysis_root / 'archive_manifest.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({k: v for k, v in inventory.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    main()
