"""Paired forecast comparison with temporal and cross-station dependence."""
import numpy as np
import pandas as pd
from scipy import stats


ID_COLUMNS = ['dataset', 'dataset_params_test_year', 'origin', 'horizon', 'target_date']


def pair_predictions(left, right, loss='absolute'):
    paired = left.merge(right, on=ID_COLUMNS, how='inner', suffixes=('_a', '_b'),
                        validate='one_to_one')
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError('Models must be compared on identical forecast cases')
    if not np.allclose(paired.y_true_a, paired.y_true_b):
        raise ValueError('Paired forecast targets differ')
    error_a, error_b = paired.y_true_a - paired.y_pred_a, paired.y_true_b - paired.y_pred_b
    if loss == 'absolute':
        paired['loss_a'], paired['loss_b'] = abs(error_a), abs(error_b)
    elif loss == 'squared':
        paired['loss_a'], paired['loss_b'] = error_a ** 2, error_b ** 2
    else:
        raise ValueError('loss must be absolute or squared')
    paired['loss_difference'] = paired.loss_a - paired.loss_b
    return paired


def dependence_diagnostics(paired, max_lag=30):
    rows = []
    for keys, group in paired.groupby(['dataset', 'horizon']):
        series = group.sort_values('target_date').loss_difference
        row = {'dataset': keys[0], 'horizon': keys[1], 'n': len(series)}
        for lag in (1, 3, 7, 14, 30):
            if lag <= max_lag and len(series) > lag:
                row[f'autocorrelation_lag_{lag}'] = series.autocorr(lag)
        rows.append(row)
    daily = paired.groupby(['target_date', 'dataset']).loss_difference.mean().unstack()
    return pd.DataFrame(rows), daily.corr(min_periods=20)


def diebold_mariano_hac(paired, max_lag=None):
    """HAC test of zero mean loss difference, reported per station/horizon."""
    rows = []
    for (station, horizon), group in paired.groupby(['dataset', 'horizon']):
        d = group.sort_values('target_date').loss_difference.to_numpy(float)
        n, lag = len(d), int(max_lag if max_lag is not None else max(0, horizon - 1))
        centered = d - d.mean()
        long_variance = np.dot(centered, centered) / n
        for k in range(1, min(lag, n - 1) + 1):
            covariance = np.dot(centered[k:], centered[:-k]) / n
            long_variance += 2 * (1 - k / (lag + 1)) * covariance
        statistic = d.mean() / np.sqrt(long_variance / n) if long_variance > 0 else np.nan
        pvalue = 2 * stats.norm.sf(abs(statistic)) if np.isfinite(statistic) else np.nan
        rows.append({'dataset': station, 'horizon': horizon, 'n': n,
                     'mean_loss_difference': d.mean(), 'dm_hac_statistic': statistic,
                     'p_value': pvalue, 'hac_lag': lag})
    result = pd.DataFrame(rows)
    result['p_value_holm'] = holm_correction(result.p_value.to_numpy())
    return result


def holm_correction(pvalues):
    values = np.asarray(pvalues, float)
    adjusted = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def synchronized_block_bootstrap(paired, block_length=30, repetitions=5000, seed=123):
    """Resample calendar-date blocks jointly across stations and horizons."""
    daily = paired.groupby('target_date').loss_difference.mean().sort_index()
    values, n = daily.to_numpy(), len(daily)
    if not 1 <= block_length <= n:
        raise ValueError('Invalid block length')
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block_length + 1)
    estimates = np.empty(repetitions)
    for repetition in range(repetitions):
        sample = []
        while len(sample) < n:
            start = rng.choice(starts)
            sample.extend(values[start:start + block_length])
        estimates[repetition] = np.mean(sample[:n])
    mean = values.mean()
    return {'mean_loss_difference': mean,
            'ci_lower': np.quantile(estimates, 0.025),
            'ci_upper': np.quantile(estimates, 0.975),
            'probability_a_better': np.mean(estimates < 0),
            'relative_improvement_percent': -100 * mean / paired.loss_b.mean(),
            'paired_standardized_effect': mean / values.std(ddof=1),
            'block_length': block_length, 'bootstrap_repetitions': repetitions}
