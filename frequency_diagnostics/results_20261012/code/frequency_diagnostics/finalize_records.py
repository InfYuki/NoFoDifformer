"""Wait for the paired reruns, verify full checkpoints, and archive metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

DATASETS = ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    root = args.input
    while True:
        ready = all((root / d / 'manifest.json').is_file()
                    and json.loads((root / d / 'manifest.json').read_text())['status'] == 'complete'
                    for d in DATASETS)
        if ready:
            break
        time.sleep(30)
    subprocess.run([sys.executable, '-u', '-m', 'frequency_diagnostics.reevaluate', '--input', str(root)], check=True)
    checked = 0
    for dataset in DATASETS:
        for path in (root / dataset).glob('*/split_*/snapshots.json'):
            for record in json.loads(path.read_text())['saved']:
                assert digest(path.parent / (record['name'] + '.pt')) == record['checkpoint_sha256']
                assert digest(path.parent / (record['name'] + '.npz')) == record['npz_sha256']
                checked += 1
    (root / 'full_checkpoint_audit.json').write_text(json.dumps({'status': 'passed', 'full_states_checked': checked,
                                        'checkpoint_files_preserved_on_server': True}, indent=2))
    project = Path(__file__).resolve().parents[1]
    source = root / 'source'
    for path in [project / 'models/model_DTGFKAN.py', project / 'ablations/models.py', project / 'ablations/protocol.py',
                 *sorted((project / 'frequency_diagnostics').glob('*.py'))]:
        target = source / path.relative_to(project)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    target = root / 'complete_records.tar.gz'
    members = []
    with tarfile.open(str(target), 'w:gz') as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix in ('.npz', '.json', '.jsonl', '.log', '.py'):
                name = path.relative_to(root).as_posix()
                archive.add(str(path), arcname=name)
                members.append(name)
    manifest = {'status': 'complete', 'sha256': digest(target), 'bytes': target.stat().st_size,
                'files': members, 'full_states_checked': checked, 'runs': 180,
                'full_checkpoints_in_archive': False}
    (root / 'archive_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('DIAGNOSTIC_RECORDS_READY', manifest['sha256'], manifest['bytes'], flush=True)


if __name__ == '__main__':
    main()
