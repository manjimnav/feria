"""Explain current validation-selected TSL fits for the manuscript families."""
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import pandas as pd

from .analysis import GROUP_KEYS, load_results
from .figures import (figure4_shap, figure5_pattern_timelines,
                      figure6_pattern_network)


TSL_MODELS = ('dense', 'lstm', 'tcn', 'transformer')
TSL = 'TimeSelectionLayer'
LOCAL_MODEL = 'transformer'
GLOBAL_MODEL = 'lstm'
MODEL_LABELS = {'dense': 'TFF', 'lstm': 'TLSTM', 'tcn': 'TTCN',
                'transformer': 'TTransformer'}
PATTERN_SETTINGS = {'minimum_support': .2, 'minimum_confidence': .7,
    'maximum_pattern_length': 3, 'maximum_discovered_patterns': 2000,
    'gap_semantics': '0 to 7 intervening days'}


def _current_tsl_runs(root, scope, model, seed):
    """Match repetitions to the current validation winner before choosing fits."""
    if model not in TSL_MODELS:
        raise ValueError(f'Request a supported TSL backbone: {TSL_MODELS}')
    root = Path(root)
    tuning_path = root / ('results.csv' if scope == 'local' else 'global/tuning_results.csv')
    repeated_path = root / ('seed_runs/results.csv' if scope == 'local' else 'global/results.csv')
    columns = GROUP_KEYS + ['code', 'root_mean_squared_error_valid', 'protocol_version', 'seed']
    tuning = pd.read_csv(tuning_path, usecols=lambda column: column in columns)
    runs = load_results(repeated_path)
    expected = {(station, year) for station in tuning.dataset.unique()
                for year in tuning.dataset_params_test_year.unique()}
    tuning = tuning[tuning.model_name.eq(model) & tuning.selection_name.eq(TSL)].copy()
    runs = runs[runs.model_name.eq(model) & runs.selection_name.eq(TSL)
                & runs.seed.eq(seed)].copy()
    if scope == 'local' and 'seed' in tuning:
        tuning = tuning[tuning.seed.eq(123)]
    if tuning.empty or not tuning.protocol_version.eq('sagra_rolling_v1').all():
        raise ValueError(f'No revised {scope} {model}/TSL tuning results')
    if not np.isfinite(tuning.root_mean_squared_error_valid).all():
        raise ValueError(f'Non-finite {scope} validation errors')
    chosen = tuning.loc[tuning.groupby(GROUP_KEYS).root_mean_squared_error_valid.idxmin()]
    actual = set(chosen[['dataset', 'dataset_params_test_year']].itertuples(index=False, name=None))
    if expected != actual:
        raise ValueError(f'Incomplete {scope} TSL tuning folds: {sorted(expected - actual)}')
    current = runs.merge(chosen[GROUP_KEYS + ['code']].rename(
        columns={'code': 'current_tuning_code'}), on=GROUP_KEYS, validate='many_to_one')
    current = current[current.tuning_code.eq(current.current_tuning_code)].copy()
    if current.duplicated(GROUP_KEYS + ['seed']).any():
        raise ValueError(f'Duplicate current {scope} repetitions')
    actual = set(current[['dataset', 'dataset_params_test_year']].itertuples(index=False, name=None))
    if expected != actual:
        raise ValueError(f'Missing current {scope} {model}/TSL fits for seed {seed}: '
                         f'{sorted(expected - actual)}')
    return current.drop(columns='current_tuning_code').sort_values(
        ['dataset', 'dataset_params_test_year']).reset_index(drop=True)


def _local_winners(root, seeds, model=LOCAL_MODEL):
    return _current_tsl_runs(root, 'local', model, int(seeds[0]))


def _global_winners(root, seed, model=GLOBAL_MODEL):
    return _current_tsl_runs(root, 'global', model, int(seed))


def _identity(run, horizon):
    return {'dataset': run.dataset, 'test_year': int(run.dataset_params_test_year),
        'model': run.model_name, 'selection': run.selection_name,
        'seed': int(run.seed), 'horizon': int(horizon), 'run_code': run.code}


def _identified(frame, identity, global_frame=False):
    keys = identity.keys() - ({'dataset'} if global_frame else set())
    return all(key in frame and frame[key].eq(identity[key]).all() for key in keys)


def _local_cache(output, identity, metadata):
    """Reject incomplete, stale or misidentified caches, including legacy paths."""
    try:
        semantics = json.loads((output / 'semantics.json').read_text())
        if any(semantics.get(k) != v for k, v in {**identity, **PATTERN_SETTINGS}.items()):
            return None
        if semantics.get('shap_filter') != 'cumulative 90% training mean absolute SHAP after TimeSelectionLayer':
            return None
        features = pd.read_csv(output / 'feature_filter.csv')
        if features.feature.tolist() != metadata['features']:
            return None
        if set(features.loc[features.tsl_selected, 'feature']) != set(metadata['selected_features']):
            return None
        if (features.shap_retained & ~features.tsl_selected).any():
            return None
        for partition in ('training', 'validation', 'test'):
            values = np.load(output / f'{partition}_shap.npy', mmap_mode='r', allow_pickle=False)
            if values.ndim != 2 or values.shape[1] != len(features) or not np.isfinite(values).all():
                return None
            if partition == 'training' and not np.allclose(
                    np.abs(values).mean(axis=0), features.training_mean_absolute_shap,
                    rtol=1e-6, atol=1e-9):
                return None
        discovery = pd.read_csv(output / 'validation_patterns.csv')
        confirmed = pd.read_csv(output / 'test_patterns.csv')
        for frame in (discovery, confirmed):
            if not {'pattern', 'outcome', 'support', 'confidence', 'contradiction',
                    'combined_score', 'mean_absolute_shap'} <= set(frame):
                return None
            if not _identified(frame, identity) or frame.duplicated(['pattern', 'outcome']).any():
                return None
            if not frame.empty and ((frame.support < .2) | (frame.confidence < .7)).any():
                return None
        if not set(zip(confirmed.pattern, confirmed.outcome)).issubset(
                set(zip(discovery.pattern, discovery.outcome))):
            return None
        return discovery, confirmed, features
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _global_cache(output, identity, metadata):
    try:
        importance = pd.read_csv(output / 'training_shap_importance.csv')
        if importance.empty or not _identified(importance, identity, global_frame=True):
            return None
        if importance.duplicated(['dataset', 'feature']).any():
            return None
        if set(importance.dataset) != set(metadata['stations']) | {'ALL_STATIONS'}:
            return None
        weighted, count = np.zeros(len(metadata['features'])), 0
        for station, rows in importance.groupby('dataset', sort=False):
            if rows.feature.tolist() != metadata['features']:
                return None
            if set(rows.loc[rows.tsl_selected, 'feature']) != set(metadata['selected_features']):
                return None
            if (rows.shap_retained & ~rows.tsl_selected).any():
                return None
            if station == 'ALL_STATIONS':
                continue
            values = np.load(output / f'training_shap_{station}.npy', mmap_mode='r', allow_pickle=False)
            if values.ndim != 2 or values.shape[1] != len(rows) or not np.isfinite(values).all():
                return None
            mean = np.abs(values).mean(axis=0)
            if not np.allclose(mean, rows.training_mean_absolute_shap, rtol=1e-6, atol=1e-9):
                return None
            weighted += mean * len(values)
            count += len(values)
        if not count or not np.allclose(weighted / count,
                importance.loc[importance.dataset.eq('ALL_STATIONS'), 'training_mean_absolute_shap'],
                rtol=1e-6, atol=1e-9):
            return None
        return importance
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _output_path(output_root, scope, run, horizon):
    base = output_root / scope
    if scope == 'local':
        base /= run.dataset
    return (base / run.model_name / run.selection_name /
            str(int(run.dataset_params_test_year)) / f'seed_{int(run.seed)}' /
            run.code / f'h{int(horizon)}')


def _copy_cache(source, destination, names):
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(source / name, destination / name)


def _write_csv(frame, path):
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run_explainability_batch(result_root, seeds=(123, 456, 789, 1011, 2025),
                             horizons=(1, 2, 3), force=False, include_global=True,
                             local_model=LOCAL_MODEL, global_model=GLOBAL_MODEL):
    """Explain fixed TSL families, using each fold's current validation winner."""
    root = Path(result_root)
    seeds, horizons = tuple(seeds), tuple(horizons)
    if not seeds or not horizons or len(set(horizons)) != len(horizons) or not set(horizons) <= {1, 2, 3}:
        raise ValueError('Supply a reference seed and distinct horizons in {1, 2, 3}')
    # Preflight both scopes before writing anything or starting expensive SHAP work.
    winners = _local_winners(root, seeds, local_model)
    global_winners = (_global_winners(root, int(seeds[0]), global_model)
                      if include_global and (root / 'global/results.csv').exists()
                      else pd.DataFrame())
    output_root = root / 'explainability'
    output_root.mkdir(parents=True, exist_ok=True)
    print(f'Explainability: {MODEL_LABELS[local_model]}, {len(winners)} local fits; '
          f'{MODEL_LABELS[global_model]}, {len(global_winners)} global fits; horizons={horizons}', flush=True)
    validation_frames, test_frames, global_frames = [], [], []
    total = (len(winners) + len(global_winners)) * len(horizons)
    completed, started = 0, monotonic()
    for scope, selected in (('local', winners), ('global', global_winners)):
        for run in selected.itertuples():
            run_dir = root / ('seed_runs/runs' if scope == 'local' else 'global/runs') / run.code
            metadata = json.loads((run_dir / 'metadata.json').read_text())
            for horizon in horizons:
                identity = _identity(run, horizon)
                output = _output_path(output_root, scope, run, horizon)
                reader = _local_cache if scope == 'local' else _global_cache
                cached = None if force else reader(output, identity, metadata)
                if cached is None and not force:
                    # Preserve old outputs; migrate only a verified matching cache.
                    legacy = (output_root / 'local' / run.dataset / run.model_name
                              if scope == 'local' else output_root / 'global')
                    legacy = legacy / str(int(run.dataset_params_test_year)) / f'seed_{int(run.seed)}' / f'h{horizon}'
                    cached = reader(legacy, identity, metadata)
                    if cached is not None:
                        names = (['semantics.json', 'feature_filter.csv', 'validation_patterns.csv',
                                  'test_patterns.csv', 'training_shap.npy', 'validation_shap.npy', 'test_shap.npy']
                                 if scope == 'local' else ['training_shap_importance.csv'] +
                                 [f'training_shap_{s}.npy' for s in metadata['stations']])
                        _copy_cache(legacy, output, names)
                label = f'{scope} {run.dataset} {int(run.dataset_params_test_year)} H{horizon} {run.code}'
                print(f'[{completed + 1}/{total}] {label}: '
                      f'{"verified cache" if cached is not None else "computing SHAP"}', flush=True)
                if cached is None:
                    if scope == 'local':
                        from .explainability import analyze_saved_run
                        analyze_saved_run(run_dir, output, horizon=int(horizon), require_tsl=True)
                    else:
                        from .global_explainability import analyze_global_training_shap
                        analyze_global_training_shap(run_dir, output, horizon=int(horizon))
                    cached = reader(output, identity, metadata)
                    if cached is None:
                        raise ValueError(f'Generated {label} failed provenance/completeness checks')
                if scope == 'local':
                    discovery, confirmed, features = cached
                    validation_frames.append(discovery)
                    test_frames.append(confirmed)
                    figure4_shap(features, output / 'figure4_training_shap.png',
                                 title=f'{run.dataset}: {MODEL_LABELS[run.model_name]}, H{horizon}')
                    if not confirmed.empty:
                        figure5_pattern_timelines(confirmed, output / 'figure5_patterns.png')
                        figure6_pattern_network(confirmed, output / 'figure6_network.png')
                else:
                    global_frames.append(cached)
                    aggregate = cached[cached.dataset.eq('ALL_STATIONS')]
                    figure4_shap(aggregate, output / 'global_training_shap.png',
                                 title=f'Global {MODEL_LABELS[run.model_name]}: training SHAP, H{horizon}')
                completed += 1
                print(f'    Completed {completed}/{total}; elapsed {monotonic() - started:.1f} s', flush=True)
    validation = pd.concat(validation_frames, ignore_index=True)
    confirmed = pd.concat(test_frames, ignore_index=True)
    importance = pd.concat(global_frames, ignore_index=True) if global_frames else pd.DataFrame()
    for frame in (validation, confirmed):
        if frame.duplicated(['run_code', 'horizon', 'pattern', 'outcome']).any():
            raise ValueError('Duplicate pattern identities in aggregate')
    if not importance.empty and importance.duplicated(['run_code', 'horizon', 'dataset', 'feature']).any():
        raise ValueError('Duplicate global SHAP identities in aggregate')
    # Publish aggregates only after all requested explanations pass their checks.
    _write_csv(winners, output_root / 'selected_local_models.csv')
    _write_csv(validation, output_root / 'validation_patterns.csv')
    _write_csv(confirmed, output_root / 'test_confirmed_patterns.csv')
    if not global_winners.empty:
        _write_csv(global_winners, output_root / 'selected_global_models.csv')
        _write_csv(importance, output_root / 'global_training_shap_importance.csv')
    if not confirmed.empty:
        figure5_pattern_timelines(confirmed, root / 'analysis/figure5_patterns.png')
        figure6_pattern_network(confirmed, root / 'analysis/figure6_network.png')
    print(f'Explainability completed: {len(validation)} validation patterns, '
          f'{len(confirmed)} confirmed patterns, {len(importance)} global SHAP rows. '
          f'Outputs: {output_root}', flush=True)
    return validation, confirmed, importance
