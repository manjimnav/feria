"""Feature-retention, selection-stability and TSL sensitivity summaries."""
import ast
from itertools import combinations

import numpy as np
import pandas as pd


def _as_list(value):
    return ast.literal_eval(value) if isinstance(value, str) else list(value)


def selection_long_table(results):
    rows = []
    for run in results.itertuples():
        universe, selected = _as_list(run.features), set(_as_list(run.selected_features))
        for horizon in range(1, int(run.dataset_params_pred_len) + 1):
            for feature in universe:
                rows.append({'dataset': run.dataset, 'test_year': int(run.dataset_params_test_year),
                    'model': run.model_name, 'selection': run.selection_name,
                    'seed': int(getattr(run, 'seed', 123)), 'horizon': horizon,
                    'feature': feature, 'selected': feature in selected,
                    'mask_scope': 'shared_across_horizons',
                    'n_original': len(universe), 'n_retained': len(selected),
                    'percentage_retained': 100 * len(selected) / len(universe),
                    'code': run.code})
    return pd.DataFrame(rows)


def stability_tables(results):
    """Pairwise Jaccard and chance-adjusted overlap for unequal subset sizes."""
    records, frequencies = [], []
    keys = ['dataset', 'model_name', 'selection_name']
    for group_key, group in results.groupby(keys):
        selections = [(row.code, set(_as_list(row.selected_features)),
                       set(_as_list(row.features))) for row in group.itertuples()]
        universe = set().union(*(item[2] for item in selections))
        p = len(universe)
        for feature in sorted(universe):
            frequencies.append({**dict(zip(keys, group_key)),
                'feature': feature,
                'selection_frequency': np.mean([feature in item[1] for item in selections]),
                'n_runs': len(selections)})
        for (code_a, a, _), (code_b, b, _) in combinations(selections, 2):
            overlap, ka, kb = len(a & b), len(a), len(b)
            expected = ka * kb / p if p else np.nan
            denominator = min(ka, kb) - expected
            adjusted = ((overlap - expected) / denominator
                        if denominator > 0 else float(overlap == min(ka, kb)))
            records.append({**dict(zip(keys, group_key)),
                'code_a': code_a, 'code_b': code_b,
                'jaccard': overlap / len(a | b) if a | b else 1.0,
                'chance_adjusted_overlap': adjusted,
                'n_universe': p, 'n_a': ka, 'n_b': kb})
    return pd.DataFrame(frequencies), pd.DataFrame(records)


def regularization_summary(results):
    required = {'selection_params_regularization', 'root_mean_squared_error',
                'n_selected_features'}
    if not required.issubset(results):
        raise ValueError(f'Missing sensitivity columns: {sorted(required - set(results))}')
    keys = ['dataset', 'model_name', 'dataset_params_test_year',
            'selection_params_regularization']
    summary = results.groupby(keys, dropna=False).agg(
        mean_rmse=('root_mean_squared_error', 'mean'),
        sd_rmse=('root_mean_squared_error', 'std'),
        mean_selected=('n_selected_features', 'mean'),
        sd_selected=('n_selected_features', 'std'),
        runs=('code', 'nunique')).reset_index()
    stability_rows = []
    for group_key, group in results.groupby(keys, dropna=False):
        sets = [set(_as_list(value)) for value in group.selected_features]
        universe = set().union(*(set(_as_list(value)) for value in group.features))
        pair_rows = []
        for a, b in combinations(sets, 2):
            overlap, ka, kb, p = len(a & b), len(a), len(b), len(universe)
            expected = ka * kb / p if p else np.nan
            denominator = min(ka, kb) - expected
            pair_rows.append((
                overlap / len(a | b) if a | b else 1.0,
                ((overlap - expected) / denominator
                 if denominator > 0 else float(overlap == min(ka, kb))),
            ))
        stability_rows.append({**dict(zip(keys, group_key)),
            'mean_pairwise_jaccard': np.mean([row[0] for row in pair_rows]) if pair_rows else np.nan,
            'mean_chance_adjusted_overlap': np.mean([row[1] for row in pair_rows]) if pair_rows else np.nan,
            'stability_pairs': len(pair_rows)})
    return summary.merge(pd.DataFrame(stability_rows), on=keys, how='left')
