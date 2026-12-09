"""Native PyTorch float64 response reference from each real saved bank state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ablations.models import AblationBank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    grid = np.linspace(0, 2, 512, dtype=np.float64)
    sampled = torch.as_tensor(grid, device='cuda', dtype=torch.float64)
    rows = []
    for dataset in ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas'):
        directory = args.input / dataset
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['status'] == 'complete'
        config = manifest['config']
        bank = AblationBank(k=config['k'], hidden_dim=config['dim'], num_freq=config['num_freq'],
                            num_layers=config['num_layers'], Omega=config['Omega'], delta_min=config['delta_min'])
        bank.set_mode('fixed_harmonic')
        bank = bank.to(device='cuda', dtype=torch.float64)
        for snapshots_path in sorted(directory.glob('*/split_*/snapshots.json')):
            snapshots = json.loads(snapshots_path.read_text())
            for record in snapshots['saved']:
                path = snapshots_path.parent / (record['name'] + '.npz')
                assert hashlib.sha256(path.read_bytes()).hexdigest() == record['npz_sha256']
                with np.load(str(path)) as values:
                    state = {key: torch.as_tensor(values[key], device='cuda', dtype=torch.float64)
                             for key in bank.state_dict() if key != 'harmonic_bank'}
                    # Preserve the actual training-dtype mapped frequencies,
                    # rather than reconstructing a different float64 map.
                    state['harmonic_bank'] = torch.stack([torch.as_tensor(values[f'omega_{layer}'],
                       device='cuda', dtype=torch.float64) for layer in range(config['num_layers'])])
                    bank.load_state_dict(state)
                    alpha = torch.as_tensor(values['alpha'], device='cuda', dtype=torch.float64)
                with torch.no_grad():
                    response = F.linear(torch.cat(bank(sampled), dim=1), alpha).cpu().numpy().reshape(-1)
                target = snapshots_path.parent / (record['name'] + '_response64.npz')
                np.savez_compressed(str(target), grid=grid, response=response)
                rows.append({'file': str(target.relative_to(args.input)), 'source_npz_sha256': record['npz_sha256'],
                             'epoch': record['epoch'], 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        print('FLOAT64_REFERENCE_COMPLETE', dataset, flush=True)
    report = {'status': 'complete', 'responses': rows, 'dtype': 'float64',
              'training_dtype_preserved_bank': True, 'grid_points': 512,
              'torch': torch.__version__, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.input / 'response_reference_manifest.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
