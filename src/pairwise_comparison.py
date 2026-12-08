"""Date-synchronized comparisons of repeated local forecasting methods.

Losses, rather than predictions, are averaged across initializations. Station and
year weights reproduce the publication's macro MAE exactly. Daily contributions
retain contemporaneous station/horizon dependence; HAC and resampling never bridge
the gaps between rolling test years.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from .statistics import ID_COLUMNS, holm_correction


def collapse_initializations(predictions, seeds, value_column=None):
    """Average absolute losses or supplied metric contributions over complete fits."""
    if predictions.duplicated(ID_COLUMNS + ['seed']).any():
        raise ValueError('Duplicate case/initialization predictions')
    if not np.isfinite(predictions[['y_true', 'y_pred']].to_numpy()).all():
        raise ValueError('Non-finite predictions')
    expected = set(seeds)
    if set(predictions.seed) != expected:
        raise ValueError('Incomplete initializations')
    ordered = predictions.sort_values(ID_COLUMNS + ['seed'])
    reference, losses = None, []
    for seed in sorted(expected):
        part = ordered[ordered.seed.eq(seed)].set_index(ID_COLUMNS)
        if reference is None:
            reference = part[['y_true', 'target_imputed']]
        elif (not part.index.equals(reference.index) or
              not np.allclose(part.y_true, reference.y_true, rtol=0, atol=1e-8) or
              not np.array_equal(part.target_imputed, reference.target_imputed)):
            raise ValueError('Initializations use different dated targets')
        values = ((part.y_pred - part.y_true).abs().to_numpy() if value_column is None
                  else part[value_column].to_numpy(float))
        if not np.isfinite(values).all():
            raise ValueError('Non-finite metric contributions')
        losses.append(values)
    return pd.Series(np.mean(losses, axis=0), index=reference.index), reference


def balanced_daily_losses(losses, station_weighting='equal'):
    """Preserve equal station/year weighting when station case counts differ.

Within year y, a case at station s has weight 1/(S_y N_sy). Summing
contributions by target date, then multiplying by the number of dates T_y,
gives a daily series whose mean is exactly the station-macro annual MAE.
"""
    if losses.empty or losses.index.duplicated().any():
        raise ValueError('Expected unique dated forecast cases')
    if not np.isfinite(losses.to_numpy()).all():
        raise ValueError('Non-finite losses')
    if station_weighting not in ('equal', 'cases'):
        raise ValueError('Unknown station weighting')
    frame = losses.reset_index()
    names = list(losses.columns)
    year = 'dataset_params_test_year'
    station_counts = frame.groupby([year, 'dataset']).size()
    station_sets = frame.groupby(year).dataset.agg(lambda x: frozenset(x))
    if len(set(station_sets)) != 1:
        raise ValueError('The station universe changes between folds')
    records = []
    for test_year, group in frame.groupby(year, sort=True):
        counts = station_counts.loc[test_year]
        weights = (group.dataset.map(1 / (len(counts) * counts)).to_numpy()
                   if station_weighting == 'equal' else np.full(len(group), 1 / len(group)))
        weighted = group[names].mul(weights, axis=0)
        weighted.index = pd.DatetimeIndex(group.target_date)
        daily = weighted.groupby(level=0).sum().sort_index()
        if not daily.index.equals(pd.date_range(daily.index.min(), daily.index.max(), freq='D')):
            raise ValueError('Internal calendar gaps require explicit handling before daily HAC')
        daily *= len(daily)
        daily[year] = test_year
        daily = daily.set_index(year, append=True).reorder_levels([year, 'target_date'])
        records.append(daily)
    return pd.concat(records).sort_index()


def annual_hac_comparison(daily, left, right, lag=30):
    """Normal-reference loss comparison with Bartlett HAC within test years.

    Fold-specific means may differ. The estimand is their equal-weight mean;
    its variance is the sum of fold-mean HAC variances divided by K**2.
    Test-year gaps are longer than the kernel bandwidth in the current protocol.
    """
    if lag < 0 or int(lag) != lag:
        raise ValueError('Invalid HAC lag')
    means, variances = [], []
    for _, group in daily.groupby(level='dataset_params_test_year', sort=True):
        difference = (group[left] - group[right]).to_numpy(float)
        n = len(difference)
        if n < 2 or not np.isfinite(difference).all():
            raise ValueError('Insufficient finite daily observations')
        bandwidth = min(int(lag), n - 1)
        centered = difference - difference.mean()
        long_variance = float(centered @ centered) / n
        for k in range(1, bandwidth + 1):
            long_variance += 2 * (1 - k / (bandwidth + 1)) * (centered[k:] @ centered[:-k]) / n
        means.append(float(difference.mean()))
        variances.append(max(0., float(long_variance)) / n)
    effect = float(np.mean(means))
    variance = float(np.sum(variances) / len(means)**2)
    standard_error = float(np.sqrt(variance))
    if standard_error:
        statistic = effect / standard_error
        pvalue = float(2 * stats.norm.sf(abs(statistic)))
    else:
        statistic = 0. if effect == 0 else float(np.copysign(np.inf, effect))
        pvalue = 1. if effect == 0 else 0.
    return {'mean_difference': effect, 'hac_standard_error': standard_error,
        'dm_hac_statistic': statistic, 'p_value': pvalue, 'hac_lag': int(lag),
        'n_dates': len(daily), 'n_years': len(means)}


def synchronized_annual_bootstrap(daily, block_length=30, repetitions=5000, seed=123):
    """Resample the same within-year date blocks for every method simultaneously."""
    groups = [group.to_numpy(float) for _, group in
              daily.groupby(level='dataset_params_test_year', sort=True)]
    if (repetitions < 1 or int(repetitions) != repetitions or block_length < 1
            or int(block_length) != block_length or any(len(g) < block_length for g in groups)):
        raise ValueError('Invalid bootstrap settings')
    rng = np.random.default_rng(seed)
    estimates = np.zeros((repetitions, daily.shape[1]))
    for values in groups:
        n = len(values)
        count = int(np.ceil(n / block_length))
        for first in range(0, repetitions, 128):
            batch = min(128, repetitions - first)
            starts = rng.integers(0, n - block_length + 1, size=(batch, count))
            indices = (starts[:, :, None] + np.arange(block_length)).reshape(batch, -1)[:, :n]
            estimates[first:first + batch] += values[indices].mean(axis=1) / len(groups)
    return estimates


def compare_methods(daily, lag=30, block_length=30, repetitions=5000, seed=123):
    draws = synchronized_annual_bootstrap(daily, block_length, repetitions, seed)
    rows = []
    methods = list(daily.columns)
    means = daily.groupby(level='dataset_params_test_year').mean().mean()
    for i, j in itertools.combinations(range(len(methods)), 2):
        left, right = methods[i], methods[j]
        row = annual_hac_comparison(daily, left, right, lag)
        low, high = np.quantile(draws[:, i] - draws[:, j], [.025, .975])
        rows.append({'method_a': left, 'method_b': right, 'mae_a': means[left],
            'mae_b': means[right], **row, 'ci_lower': low, 'ci_upper': high,
            'block_length': block_length, 'bootstrap_repetitions': repetitions})
    result = pd.DataFrame(rows)
    result['p_value_holm'] = holm_correction(result.p_value.to_numpy())
    result['significant_holm'] = result.p_value_holm.lt(.05)
    result['favoured_method'] = np.where(result.significant_holm,
        np.where(result.mean_difference.lt(0), result.method_a, result.method_b), '')
    return result


def comparison_matrices(results, methods):
    effects = pd.DataFrame(np.nan, index=methods, columns=methods)
    pvalues, lower, upper = (effects.copy() for _ in range(3))
    for row in results.itertuples():
        a, b = row.method_a, row.method_b
        if a not in methods or b not in methods:
            continue
        effects.loc[a,b], effects.loc[b,a] = row.mean_difference, -row.mean_difference
        pvalues.loc[a,b] = pvalues.loc[b,a] = row.p_value_holm
        lower.loc[a,b], upper.loc[a,b] = row.ci_lower, row.ci_upper
        lower.loc[b,a], upper.loc[b,a] = -row.ci_upper, -row.ci_lower
    return effects, pvalues, lower, upper
