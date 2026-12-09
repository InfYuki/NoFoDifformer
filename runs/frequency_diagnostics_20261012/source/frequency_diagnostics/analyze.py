"""Audit all genuine snapshots and produce diagnostic CSVs and figures."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from frequency_diagnostics.metrics import GRID, SVD_RTOL, frequency_metrics, response, response_metrics
from frequency_diagnostics.plotting import save_figure, style_axis

DATASETS = ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas')
VARIANTS = ('fixed_harmonic', 'frozen_initial', 'learned_initial')
NAMES = {'fixed_harmonic': 'Fixed harmonic', 'frozen_initial': 'Frozen initialization',
         'learned_initial': 'Learned frequencies'}
COLORS = ('#666666', '#D55E00', '#0072B2')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_results(results):
    rows = []
    for control in VARIANTS[:2]:
        family = []
        for dataset in DATASETS:
            frame = results[results.dataset == dataset].pivot(index='split_seed', columns='variant', values='test_accuracy')
            delta = 100 * (frame.learned_initial - frame[control]).to_numpy()
            mean, sd = float(delta.mean()), float(delta.std(ddof=1))
            margin = stats.t.ppf(.975, 9) * sd / np.sqrt(10)
            p = float(stats.ttest_1samp(delta, 0).pvalue) if sd > 0 else (1.0 if mean == 0 else 0.0)
            family.append({'dataset': dataset, 'control': control, 'n': 10, 'mean_delta_pp': mean,
                           'sample_sd_pp': sd, 'ci95_low_pp': mean - margin, 'ci95_high_pp': mean + margin,
                           'p_two_sided': p})
        ordered = sorted(range(6), key=lambda i: family[i]['p_two_sided'])
        adjusted = 0
        for position, index in enumerate(ordered):
            adjusted = max(adjusted, min(1., (6 - position) * family[index]['p_two_sided']))
            family[index]['p_holm_six_datasets'] = adjusted
        rows.extend(family)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True, help='Original six-dataset controlled records')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frequency_rows, response_rows, result_rows, audits = [], [], [], []
    response_arrays, trajectory_arrays = {}, {}
    manifests = {}
    references = json.loads((args.input / 'response_reference_manifest.json').read_text())
    assert references['status'] == 'complete' and references['dtype'] == 'float64'
    reference_records = {row['file']: row for row in references['responses']}
    full_checkpoints = json.loads((args.input / 'full_checkpoint_audit.json').read_text())
    assert full_checkpoints['status'] == 'passed'
    for dataset in DATASETS:
        root = args.input / dataset
        manifest = json.loads((root / 'manifest.json').read_text())
        assert manifest['status'] == 'complete' and manifest['split_seeds'] == list(range(1, 11))
        manifests[dataset] = manifest
        config = manifest['config']
        original_manifest = json.loads((args.original / dataset / 'manifest.json').read_text())
        assert config == original_manifest['config']
        assert manifest['original_manifest']['data_sha256'] == original_manifest['data_sha256']
        assert manifest['original_manifest']['source_sha256'] == original_manifest['source_sha256']
        assert digest(args.input / 'source/frequency_diagnostics/run.py') == manifest['runner_sha256']
        for seed in range(1, 11):
            pair_common = []
            pair_initial = []
            for variant in VARIANTS:
                directory = root / variant / f'split_{seed:02d}'
                result = json.loads((directory / 'result.json').read_text())
                original = json.loads((args.original / dataset / variant / f'split_{seed:02d}' / 'result.json').read_text())
                assert result['status'] == 'complete' and result['test_evaluations'] == 1
                assert result['split_sha256'] == original['split_sha256']
                assert result['common_initial_sha256'] == original['common_initial_sha256']
                pair_common.append(result['common_initial_sha256'])
                pair_initial.append(result['initial_spectral_sha256'])
                result_rows.append({k: v for k, v in result.items() if not isinstance(v, (dict, list))})
                logs = [json.loads(s) for s in (directory / 'train.jsonl').read_text().splitlines()]
                best = min(logs, key=lambda r: r['val_loss'])
                assert best['epoch'] == result['best_epoch'] and best['val_loss'] == result['val_loss']
                assert best['val_accuracy'] == result['val_accuracy'] and len(logs) == result['epochs_ran']
                snapshots = json.loads((directory / 'snapshots.json').read_text())
                expected = [epoch for epoch in snapshots['requested_epochs'] if epoch <= result['epochs_ran']]
                assert [r['epoch'] for r in snapshots['saved'] if r['kind'] == 'intermediate'] == expected
                assert snapshots['unreached_epochs'] == [e for e in snapshots['requested_epochs'] if e > result['epochs_ran']]
                with np.load(directory / 'initial.npz') as saved:
                    initial = {k: saved[k].copy() for k in saved.files}
                for record in snapshots['saved']:
                    path = directory / (record['name'] + '.npz')
                    assert digest(path) == record['npz_sha256']
                    assert json.loads((directory / (record['name'] + '.json')).read_text()) == record
                    if record['kind'] == 'validation_selected':
                        assert record['epoch'] == result['best_epoch']
                    with np.load(path) as saved:
                        values = {k: saved[k].copy() for k in saved.files}
                    context = {'dataset': dataset, 'variant': variant, 'split_seed': seed,
                               'snapshot': record['name'], 'kind': record['kind'], 'epoch': record['epoch']}
                    rebuilt = response(values, config, values['response_grid'].astype(np.float64))
                    error = float(np.max(np.abs(rebuilt - values['response'].reshape(-1))))
                    # Saved GPU float32 responses can use TF32 GEMMs. Do not
                    # treat their rounding difference as a formula mismatch.
                    h = response(values, config)
                    reference_path = directory / (record['name'] + '_response64.npz')
                    reference_record = reference_records[reference_path.relative_to(args.input).as_posix()]
                    assert reference_record['source_npz_sha256'] == record['npz_sha256']
                    assert reference_record['epoch'] == record['epoch']
                    assert digest(reference_path) == reference_record['sha256']
                    with np.load(reference_path) as reference:
                        assert np.array_equal(reference['grid'], GRID)
                        reference_error = float(np.max(np.abs(h - reference['response'])))
                        assert np.allclose(h, reference['response'], rtol=1e-11, atol=1e-11), path
                    response_rows.append({**context, **response_metrics(h), 'float32_reconstruction_error': error,
                                          'float64_reference_error': reference_error})
                    if record['kind'] == 'validation_selected':
                        response_arrays[(dataset, variant, seed)] = h
                    for layer in range(config['num_layers']):
                        metrics = frequency_metrics(values, initial, config, layer)
                        if variant in VARIANTS[:2]:
                            assert np.array_equal(values[f'omega_{layer}'], initial[f'omega_{layer}'])
                        frequency_rows.append({**context, 'layer': layer + 1, **metrics})
                        if seed == 1 and variant == 'learned_initial':
                            trajectory_arrays[(dataset, record['name'], layer)] = {
                                'epoch': record['epoch'], 'kind': record['kind'],
                                'displacement': values[f'omega_{layer}'].astype(float) - initial[f'omega_{layer}']}
                    audits.append({**context, 'sha256': record['npz_sha256'], 'reconstruction_error': error,
                                   'float64_reference_error': reference_error})
                # Frozen and learned start from exactly the same sampled bank and readouts.
            assert len(set(pair_common)) == 1 and pair_initial[1] == pair_initial[2]
    frequencies, responses, results = map(pd.DataFrame, (frequency_rows, response_rows, result_rows))
    assert len(audits) == len(reference_records) == full_checkpoints['full_states_checked']
    frequencies.to_csv(args.output / 'frequency_checkpoints.csv', index=False, encoding='utf-8-sig')
    responses.to_csv(args.output / 'response_checkpoints.csv', index=False, encoding='utf-8-sig')
    results.to_csv(args.output / 'classification_runs.csv', index=False, encoding='utf-8-sig')
    contrasts = paired_results(results)
    contrasts.to_csv(args.output / 'paired_accuracy.csv', index=False, encoding='utf-8-sig')
    selected = frequencies[frequencies.kind == 'validation_selected']
    selected_response = responses[responses.kind == 'validation_selected']
    summaries = []
    for (dataset, variant, layer), block in selected.groupby(['dataset', 'variant', 'layer']):
        row = {'dataset': dataset, 'variant': variant, 'layer': int(layer), 'n': len(block)}
        assert len(block) == 10
        for name in ('displacement', 'integer_distance', 'minimum_gap', 'gap_cv', 'affine_residual',
                     'saturation_fraction', 'numerical_rank', 'nonzero_singular_min', 'singular_max',
                     'collision_pairs', 'duplicate_frequencies', 'rank_rtol_1e8', 'rank_rtol_1e12'):
            values = block[name].to_numpy()
            row[name + '_mean'] = float(values.mean())
            row[name + '_sd'] = float(values.std(ddof=1))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(args.output / 'frequency_summary.csv', index=False, encoding='utf-8-sig')
    summaries = []
    for (dataset, variant), block in selected_response.groupby(['dataset', 'variant']):
        row = {'dataset': dataset, 'variant': variant, 'n': len(block)}
        assert len(block) == 10
        for name in ('low_energy', 'middle_energy', 'high_energy', 'total_variation', 'peak_location',
                     'peak_absolute_response', 'total_energy'):
            row[name + '_mean'] = float(block[name].mean())
            row[name + '_sd'] = float(block[name].std(ddof=1))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(args.output / 'response_summary.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(args.output / 'selected_response_curves.npz', grid=GRID,
                        **{f'{d}__{v}__{s}': h for (d, v, s), h in response_arrays.items()})
    figures = args.output / 'figures'
    figures.mkdir()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for ax, dataset in zip(axes.flat, DATASETS):
        for variant, color in zip(VARIANTS, COLORS):
            curves = np.stack([response_arrays[dataset, variant, seed] for seed in range(1, 11)])
            mean, sd = curves.mean(0), curves.std(0, ddof=1)
            ax.plot(GRID, mean, color=color, label=NAMES[variant])
            ax.fill_between(GRID, mean - sd, mean + sd, color=color, alpha=.1)
        ax.axvline(2 / 3, color='.5', linestyle=':', linewidth=.6)
        ax.axvline(4 / 3, color='.5', linestyle=':', linewidth=.6)
        ax.set_title(dataset.title())
        ax.set_xlabel('Eigenvalue $\\mu$')
        ax.set_ylabel('Full response $h_\\theta$')
        style_axis(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Validation-selected full responses: mean +/- split SD')
    save_figure(fig, figures, 'full_spectral_responses')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for ax, dataset in zip(axes.flat, DATASETS):
        records = [(name, row) for (d, name, layer), row in trajectory_arrays.items()
                   if d == dataset and layer == 0]
        points = sorted([row for name, row in records if row['kind'] != 'validation_selected'], key=lambda r: r['epoch'])
        epochs = [row['epoch'] for row in points]
        displacement = np.stack([row['displacement'] for row in points])
        for index in range(displacement.shape[1]):
            ax.plot(epochs, displacement[:, index], color=plt.cm.viridis(index / (displacement.shape[1] - 1)), linewidth=.7, alpha=.75)
        chosen = next(row for name, row in records if row['kind'] == 'validation_selected')
        ax.scatter(np.full(len(chosen['displacement']), chosen['epoch']), chosen['displacement'], marker='D', s=12, color='black', zorder=4)
        ax.axhline(0, color='.5', linewidth=.6)
        ax.set_title(dataset.title() + ': selected epoch ' + str(chosen['epoch']))
        ax.set_xlabel('Actual epoch')
        ax.set_ylabel('$\\omega_n(t)-\\omega_n(0)$')
        style_axis(ax)
    fig.suptitle('Learned-bank trajectories: split 1, layer 1; diamonds = selected state')
    save_figure(fig, figures, 'frequency_trajectories')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for ax, dataset in zip(axes.flat, DATASETS):
        for seed in range(1, 11):
            block = frequencies[(frequencies.dataset == dataset) & (frequencies.variant == 'learned_initial')
                                & (frequencies.split_seed == seed) & (frequencies.layer == 1)]
            points = block[block.kind != 'validation_selected'].sort_values('epoch')
            ax.plot(points.epoch, points.displacement, color='#0072B2', linewidth=.8, alpha=.35)
            chosen = block[block.kind == 'validation_selected'].iloc[0]
            ax.scatter(chosen.epoch, chosen.displacement, color='#D55E00', marker='D', s=15, zorder=4)
        ax.set_title(dataset.title())
        ax.set_xlabel('Actual epoch')
        ax.set_ylabel('Mean absolute displacement')
        style_axis(ax)
    fig.suptitle('All ten learned-bank runs; diamonds = validation-selected checkpoints')
    save_figure(fig, figures, 'displacement_all_runs')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for ax, dataset in zip(axes.flat, DATASETS):
        for variant, color in zip(VARIANTS, COLORS):
            block = selected_response[(selected_response.dataset == dataset) & (selected_response.variant == variant)]
            means = [block[name].mean() for name in ('low_energy', 'middle_energy', 'high_energy')]
            sds = [block[name].std(ddof=1) for name in ('low_energy', 'middle_energy', 'high_energy')]
            offset = (VARIANTS.index(variant) - 1) * .25
            ax.bar(np.arange(3) + offset, means, width=.23, color=color, alpha=.85, yerr=sds, capsize=2, label=NAMES[variant])
        ax.set_xticks(range(3), ['Low', 'Middle', 'High'])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Fraction of response energy')
        ax.set_title(dataset.title())
        style_axis(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Band-energy fractions: mean +/- sample SD')
    save_figure(fig, figures, 'band_energy_fractions')
    audit = {'status': 'passed', 'runs': len(results), 'snapshot_records': len(audits),
             'frequency_rows': len(frequencies), 'response_rows': len(responses),
             'svd_relative_tolerance': SVD_RTOL, 'svd_dtype': 'float64', 'grid_points': len(GRID),
             'matrix': 'per-layer concatenation of all K [1, sin(mu^k omega)/sqrt(Nf), cos(mu^k omega)/sqrt(Nf)] blocks',
             'quadrature': 'composite trapezoid; linearly interpolate sampled energy density at band boundaries',
             'gap_cv': 'population SD of all adjacent gaps / mean gap',
             'affine_residual': 'RMS residual of least-squares omega_n = a + b n, n=1..Nf',
             'saturation_fixed_harmonic': 'not applicable: frequency buffer bypasses bounded map',
             'collision_pairs': int(frequencies.collision_pairs.sum()),
             'max_response_reconstruction_error': float(responses.float32_reconstruction_error.max()),
             'max_float64_reference_error': float(responses.float64_reference_error.max()),
             'response_evaluation': 'float64 from saved float32 physical banks/readouts/alpha; verified against native PyTorch float64 encoder and alpha',
             'checks': ['all six datasets/ten paired splits/three controls complete',
                        'original data/source hashes and original paired common initialization',
                        'original splits reused', 'minimum validation loss selected state',
                        'prespecified real-epoch snapshots and SHA-256 checks',
                        'fixed/frozen banks unchanged', 'full response includes all orders and alpha',
                        'same 512 grid and quadrature; energy bands sum to one'],
             'manifests': manifests, 'snapshots': audits,
             'analysis_source_sha256': {'analyze.py': digest(Path(__file__)),
                                        'metrics.py': digest(Path(__file__).with_name('metrics.py')),
                                        'plotting.py': digest(Path(__file__).with_name('plotting.py'))}}
    (args.output / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
    print('DIAGNOSTIC_ANALYSIS_COMPLETE', len(results), len(audits), flush=True)


if __name__ == '__main__':
    main()
