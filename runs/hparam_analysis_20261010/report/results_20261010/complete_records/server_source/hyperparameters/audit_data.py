"""Verify current server input/source hashes against six search manifests."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifests = {d: json.loads((args.root / 'runs/nofo_optuna' / d / 'manifest.json').read_text())
                 for d in ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas')}
    inputs = sorted({name for m in manifests.values() for name in m['sha256']})
    current = {}
    for name in inputs:
        digest = hashlib.sha256()
        with (args.root / name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        current[name] = digest.hexdigest()
        print(name, current[name], flush=True)
    checks = [{'dataset': dataset, 'file': name, 'expected': expected,
               'actual': current[name], 'matches': current[name] == expected}
              for dataset, manifest in manifests.items() for name, expected in manifest['sha256'].items()]
    report = {'status': 'passed' if all(item['matches'] for item in checks) else 'failed',
              'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'checks': checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] != 'passed':
        raise SystemExit('Search input/source hash mismatch')


if __name__ == '__main__':
    main()
