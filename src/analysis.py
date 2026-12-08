"""SAGRA result analysis without notebook execution-order dependencies."""
import ast
import numpy as np
import pandas as pd


GROUP_KEYS = ['dataset', 'model_name', 'selection_name', 'dataset_params_test_year']


def exclude_constant_selection(results):
    """Ignore legacy Constant runs in raw results and exported analysis tables."""
    excluded = pd.Series(False, index=results.index)
    for column in ('selection_name', 'selection'):
        if column in results:
            excluded |= results[column].eq('TimeSelectionLayerConstant')
    for column, suffix in (('Model', ' / TimeSelectionLayerConstant'),
                           ('comparison', '__TimeSelectionLayerConstant')):
        if column in results:
            excluded |= results[column].astype(str).str.endswith(suffix)
    return results.loc[~excluded].copy()


def load_results(path):
    results = pd.read_csv(path)
    required = GROUP_KEYS + ['code', 'root_mean_squared_error_valid',
                             'features', 'selected_features']
    missing = set(required) - set(results.columns)
    if missing:
        raise ValueError(f'Results lack required provenance: {sorted(missing)}')
    results = exclude_constant_selection(results)
    if results['dataset_params_test_year'].isna().any():
        raise ValueError('Every result must identify its test year.')
    if 'protocol_version' not in results or not results.protocol_version.eq('sagra_rolling_v1').all():
        raise ValueError('Only the revised SAGRA protocol can be analyzed here.')
    if not results['dataset'].str.upper().str.startswith('SAGRA_').all():
        raise ValueError('Only SAGRA results are supported.')
    if results.duplicated('code').any():
        raise ValueError('Duplicate run codes; reconcile results before analysis.')
    for column in ['features', 'selected_features']:
        results[column] = results[column].map(ast.literal_eval)
    results['n_original_features'] = results.features.map(len)
    results['n_selected_features'] = results.selected_features.map(len)
    results['percentage_retained'] = (
        100 * results.n_selected_features / results.n_original_features
    )
    return results


def best_per_fold(results):
    """Select independently per test year, using only that fold's validation error."""
    results = exclude_constant_selection(results)
    valid = results[np.isfinite(results.root_mean_squared_error_valid)].copy()
    keys = GROUP_KEYS + (['seed'] if 'seed' in valid.columns else [])
    indexes = valid.groupby(keys, dropna=False).root_mean_squared_error_valid.idxmin()
    return valid.loc[indexes].sort_values(keys).reset_index(drop=True)


def paired_predictions(left_path, right_path):
    """Require identical evaluated cases; never silently compare different periods."""
    keys = ['dataset', 'dataset_params_test_year', 'origin', 'horizon', 'target_date']
    left, right = pd.read_csv(left_path), pd.read_csv(right_path)
    paired = left.merge(right, on=keys, how='outer', suffixes=('_left', '_right'),
                        validate='one_to_one', indicator=True)
    if not paired['_merge'].eq('both').all():
        raise ValueError('Forecast samples differ; inspect origin/horizon identifiers.')
    if not np.allclose(paired.y_true_left, paired.y_true_right):
        raise ValueError('Targets differ for matching forecast identifiers.')
    return paired.drop(columns='_merge')
