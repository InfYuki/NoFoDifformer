"""Finite float64 diagnostics; no infinite-frame or density claims."""
import numpy as np

GRID = np.linspace(0.0, 2.0, 512, dtype=np.float64)
SVD_RTOL = 1e-10


def blocks(grid, omega, orders):
    scale = np.sqrt(len(omega))
    return [np.column_stack((np.ones(len(grid)), np.sin(grid[:, None] ** order * omega) / scale,
                             np.cos(grid[:, None] ** order * omega) / scale))
            for order in range(1, orders + 1)]


def response(saved, config, grid=GRID):
    result = np.zeros(len(grid), dtype=np.float64)
    alpha = np.asarray(saved['alpha'], dtype=np.float64).reshape(-1)
    assert len(alpha) == config['k']
    for layer in range(config['num_layers']):
        omega = np.asarray(saved[f'omega_{layer}'], dtype=np.float64)
        for order, features in enumerate(blocks(grid, omega, config['k'])):
            key = f'readouts_layers.{layer}.{order}'
            weight = np.asarray(saved[key + '.weight'], dtype=np.float64).reshape(-1)
            bias = np.asarray(saved[key + '.bias'], dtype=np.float64).item()
            result += alpha[order] * (features @ weight + bias)
    return result


def frequency_metrics(saved, initial, config, layer):
    actual = np.asarray(saved[f'omega_{layer}'])
    omega = actual.astype(np.float64)
    start = np.asarray(initial[f'omega_{layer}'], dtype=np.float64)
    assert len(omega) == config['num_freq'] and np.isfinite(omega).all()
    gaps = np.diff(omega)
    ordinal = np.arange(1, len(omega) + 1, dtype=np.float64)
    centered = ordinal - ordinal.mean()
    slope = np.dot(centered, omega - omega.mean()) / np.dot(centered, centered)
    affine = omega.mean() + slope * centered
    matrix = np.concatenate(blocks(GRID, omega, config['k']), axis=1)
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = SVD_RTOL * singular[0]
    nonzero = singular[singular > threshold]
    saturation = np.nan
    if f'freq_deltas_layers.{layer}' in saved:
        theta = np.asarray(saved[f'freq_deltas_layers.{layer}'], dtype=np.float64)
        bias = np.asarray(saved[f'freq_bias_layers.{layer}'], dtype=np.float64).item()
        premap = np.cumsum(np.logaddexp(0, theta) + config['delta_min']) + bias
        # Stable sech^2, including large pre-map values.
        exp = np.exp(-2 * np.abs(premap / config['Omega']))
        derivative = 4 * exp / (1 + exp) ** 2
        saturation = float(np.mean(derivative < 1e-3))
        assert np.max(np.abs(config['Omega'] * np.tanh(premap / config['Omega']) - omega)) < 2e-5
    return {'displacement': float(np.mean(np.abs(omega - start))),
            'integer_distance': float(np.mean(np.abs(omega - np.rint(omega)))),
            'minimum_gap': float(gaps.min()),
            'gap_cv': float(gaps.std(ddof=0) / gaps.mean()) if gaps.mean() != 0 else np.nan,
            'affine_residual': float(np.sqrt(np.mean((omega - affine) ** 2))),
            'affine_intercept': float(omega.mean() - slope * ordinal.mean()),
            'affine_slope': float(slope), 'saturation_fraction': saturation,
            'collision_pairs': int(np.sum(actual[1:] == actual[:-1])),
            'duplicate_frequencies': int(len(actual) - len(np.unique(actual))),
            'training_dtype': str(actual.dtype), 'numerical_rank': len(nonzero),
            'matrix_rows': len(GRID), 'matrix_columns': matrix.shape[1],
            'svd_relative_tolerance': SVD_RTOL, 'svd_absolute_tolerance': float(threshold),
            'nonzero_singular_min': float(nonzero[-1]), 'singular_max': float(singular[0]),
            'retained_condition_number': float(singular[0] / nonzero[-1]),
            'rank_rtol_1e8': int(np.sum(singular > 1e-8 * singular[0])),
            'rank_rtol_1e12': int(np.sum(singular > 1e-12 * singular[0]))}


def trapezoid(values, grid):
    return float(np.sum((values[:-1] + values[1:]) * .5 * np.diff(grid)))


def integrate_band(energy, left, right):
    inside = (GRID > left) & (GRID < right)
    x = np.concatenate(([left], GRID[inside], [right]))
    y = np.concatenate(([np.interp(left, GRID, energy)], energy[inside], [np.interp(right, GRID, energy)]))
    return trapezoid(y, x)


def response_metrics(values):
    energy = values ** 2
    total = trapezoid(energy, GRID)
    bands = [integrate_band(energy, a, b) for a, b in ((0, 2 / 3), (2 / 3, 4 / 3), (4 / 3, 2))]
    assert np.isclose(sum(bands), total, rtol=1e-12, atol=1e-14)
    fractions = np.asarray(bands) / total if total > 0 else np.full(3, np.nan)
    return {'low_energy': float(fractions[0]), 'middle_energy': float(fractions[1]),
            'high_energy': float(fractions[2]), 'total_energy': total,
            'peak_location': float(GRID[np.argmax(np.abs(values))]),
            'peak_absolute_response': float(np.max(np.abs(values))),
            'total_variation': float(np.sum(np.abs(np.diff(values)))),
            'zero_response': total == 0}
