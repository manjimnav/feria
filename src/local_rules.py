"""Informative meteorological rules for each saved local TTransformer fit.

Reuse the shared-rule discovery, informativeness filters and redundancy pruning,
with one station in each sequence database. Only saved forecasts and training
SHAP are read; this module neither imports TensorFlow nor fits a predictor.
"""
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import (feature_columns, get_feature_names, get_values_and_labels_index,
                      make_windows, scale, split)
from .network_rules import RuleSettings, Sources, confirm, discover, select_meteorological_features
from .preprocessing import clean_fold


REPO = Path(__file__).resolve().parents[1]
GROUP = ['dataset', 'model_name', 'selection_name', 'dataset_params_test_year']
IDENTITY = ['station', 'test_year', 'horizon', 'run_code', 'model_name',
            'selection_name', 'model_scope', 'seed']
METRICS = ['support', 'confidence', 'lift', 'confidence_gain',
           'best_simpler_confidence', 'persistence_agreement', 'persistence_gain',
           'observed_confidence', 'opposite_latest_count', 'opposite_latest_confidence']
RULE_COLUMNS = ['rule_id', 'pattern', 'outcome', 'length', 'validation_rank', *METRICS]
TEST_COLUMNS = [*RULE_COLUMNS, 'station_pass', 'informative_pass', 'confirmed']
STATION_COLUMNS = ['station', 'n_cases', 'support_count', 'support', 'confidence',
                   'lift', 'persistence_agreement', 'persistence_gain',
                   'opposite_latest_count', 'opposite_latest_confidence',
                   'observed_confidence', 'rule_id', 'passes_support_confidence']


def implementation_hashes():
    paths = [Path(__file__), REPO/'src/network_rules.py', REPO/'src/dataset.py',
             REPO/'src/preprocessing.py']
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def current_local_runs(root, sources):
    selected = sources.csv(root/'explainability/selected_local_models.csv')
    if (selected.empty or not selected.model_name.eq('transformer').all()
            or not selected.selection_name.eq('TimeSelectionLayer').all()
            or not selected.protocol_version.eq('sagra_rolling_v1').all()
            or selected.duplicated(['dataset', 'dataset_params_test_year']).any()):
        raise ValueError('Expected one local TTransformer/TSL reference fit per station/fold')
    tuning = sources.csv(root/'results.csv', usecols=lambda name: name in
        [*GROUP, 'code', 'seed', 'root_mean_squared_error_valid'])
    tuning = tuning[tuning.model_name.eq('transformer') &
                    tuning.selection_name.eq('TimeSelectionLayer')]
    if 'seed' in tuning:
        tuning = tuning[tuning.seed.eq(123)]
    if tuning.empty or not np.isfinite(tuning.root_mean_squared_error_valid).all():
        raise ValueError('Missing or non-finite local TTransformer tuning results')
    winners = tuning.loc[tuning.groupby(GROUP).root_mean_squared_error_valid.idxmin()]
    keys = ['dataset', 'dataset_params_test_year']
    if set(selected[keys].itertuples(index=False, name=None)) != set(
            winners[keys].itertuples(index=False, name=None)):
        raise ValueError('The selected local fits do not cover the current station/folds')
    current = selected.merge(winners[GROUP+['code']].rename(columns={'code': 'current'}),
                             on=GROUP, validate='one_to_one')
    if not current.tuning_code.eq(current.current).all():
        raise ValueError('The explained local configurations have been superseded')
    return selected.sort_values(keys).reset_index(drop=True)


def load_saved_local_fold(root, run, sources, include_test=True, data_root=None):
    """Reconstruct the original cleaned/scaled windows and check dated forecasts."""
    run_directory = Path(root)/'seed_runs/runs'/run.code
    metadata = sources.json(run_directory/'metadata.json')
    parameters = metadata['parameters']
    if (parameters['model']['name'] != 'transformer'
            or parameters['selection']['name'] != 'TimeSelectionLayer'
            or parameters['dataset']['name'] != run.dataset
            or int(parameters['dataset']['params']['test_year']) != int(run.dataset_params_test_year)
            or int(parameters['seed']) != int(run.seed)):
        raise ValueError('The metadata do not identify the selected local TTransformer fit')
    code = hashlib.md5(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    if code != run.code:
        raise ValueError('Local run code differs from its saved parameters')
    data_root = Path(data_root) if data_root is not None else REPO/'data/processed_sagra_v1'
    path = data_root/run.dataset/'data.csv'
    frame = sources.csv(path, parse_dates=['date'])
    if sources.hashes[str(path.resolve())] != metadata['data_sha256']:
        raise ValueError('Station data differ from the saved training input')
    frame['year'] = frame.date.dt.year
    names = get_feature_names(frame, parameters).tolist()
    if names != metadata['features']:
        raise ValueError('Saved feature names differ from the reconstructed window')
    columns = feature_columns(frame)
    labels, _ = get_values_and_labels_index(frame)
    if len(labels) != 1 or columns[labels[0]] != 'target_et0':
        raise ValueError('Expected reference evapotranspiration as the only target')
    cleaned, _, _ = clean_fold(*split(frame, parameters),
        threshold=parameters['dataset']['params']['zscore_threshold'])
    scaled = scale(*cleaned)
    mean, deviation = np.asarray(metadata['scaler_mean']), np.asarray(metadata['scaler_scale'])
    np.testing.assert_allclose(scaled[-1].mean_, mean, rtol=0, atol=1e-10)
    np.testing.assert_allclose(scaled[-1].scale_, deviation, rtol=0, atol=1e-10)
    partitions = {}
    for index, name in enumerate(('train', 'valid', 'test')):
        if name == 'test' and not include_test:
            continue
        (x, y), origins = make_windows(scaled[index], labels, parameters, evaluation=index > 0)
        physical_x = (x.reshape(len(x), -1, len(columns))*deviation+mean).reshape(x.shape)
        partitions[name] = (physical_x, y*deviation[labels[0]]+mean[labels[0]], origins)
    training_x, training_y, _ = partitions['train']
    bases = np.array([feature.rsplit(' t-', 1)[0] for feature in names])
    thresholds = {variable: float(np.median(training_x[:, bases == variable]))
                  for variable in np.unique(bases)}
    databases = {}
    for name in ('valid', 'test') if include_test else ('valid',):
        x, y, origins = partitions[name]
        forecast = sources.csv(run_directory/f'{name}_predictions.csv',
                              parse_dates=['origin', 'target_date'])
        if (not forecast.code.eq(run.code).all() or not forecast.partition.eq(name).all()
                or not forecast.dataset.eq(run.dataset).all()
                or not forecast.dataset_params_test_year.eq(int(run.dataset_params_test_year)).all()
                or forecast.duplicated(['origin', 'horizon']).any()
                or set(forecast.horizon) != {1, 2, 3}):
            raise ValueError('Saved forecast identities differ from the selected local fit')
        for horizon in (1, 2, 3):
            rows = forecast[forecast.horizon.eq(horizon)].sort_values('origin')
            if not pd.DatetimeIndex(rows.origin).equals(origins):
                raise ValueError('Saved forecast origins differ from reconstructed local windows')
            if not (rows.target_date == rows.origin+pd.to_timedelta(horizon, unit='D')).all():
                raise ValueError('Saved forecast target dates do not match their horizon')
            np.testing.assert_allclose(rows.y_true, y[:, horizon-1], rtol=0, atol=1e-6)
            if not np.isfinite(rows[['y_true', 'y_pred']].to_numpy()).all():
                raise ValueError('Non-finite local forecasts')
            output_threshold = float(np.median(training_y[:, horizon-1]))
            cases = pd.DataFrame({'station': run.dataset, 'origin': origins,
                'predicted_high': rows.y_pred.to_numpy() > output_threshold,
                'latest_high': x[:, names.index('target_et0 t-1')] > output_threshold,
                'observed_high': rows.y_true.to_numpy() > output_threshold})
            databases[name, horizon] = {'x': x, 'cases': cases, 'names': names,
                'thresholds': thresholds, 'output_threshold': output_threshold}
    return metadata, databases, len(training_x)


def local_meteorological_features(root, run, horizon, metadata, sources, settings, n_training):
    path = (root/'explainability/local'/run.dataset/'transformer'/'TimeSelectionLayer'/
            str(int(run.dataset_params_test_year))/f'seed_{int(run.seed)}'/run.code/f'h{horizon}')
    semantics = sources.json(path/'semantics.json')
    identity = {'dataset': run.dataset, 'test_year': int(run.dataset_params_test_year),
        'model': 'transformer', 'selection': 'TimeSelectionLayer', 'seed': int(run.seed),
        'horizon': horizon, 'run_code': run.code}
    if any(semantics.get(key) != value for key, value in identity.items()):
        raise ValueError('The local training SHAP cache belongs to another fitted run')
    importance = sources.csv(path/'feature_filter.csv')
    if (importance.feature.tolist() != metadata['features']
            or importance.tsl_selected.dtype != bool
            or set(importance.loc[importance.tsl_selected, 'feature']) != set(metadata['selected_features'])):
        raise ValueError('Local SHAP feature names or TSL mask differ from saved metadata')
    values = np.load(io.BytesIO(sources.payload(path/'training_shap.npy')), allow_pickle=False)
    if values.shape != (n_training, len(importance)) or not np.isfinite(values).all():
        raise ValueError('Missing or invalid local training SHAP observations')
    np.testing.assert_allclose(np.abs(values).mean(axis=0), importance.training_mean_absolute_shap,
                               rtol=1e-6, atol=1e-9)
    meteorological = importance[importance.tsl_selected &
                               ~importance.feature.str.startswith('target_et0 t-')]
    if meteorological.training_mean_absolute_shap.sum() <= 0:
        return importance.head(0).assign(variable=pd.Series(dtype=str))
    # The shared selector expects a training-importance aggregate. Here that
    # aggregate contains only this station, never other stations' observations.
    aggregate = importance.assign(dataset='ALL_STATIONS')
    return select_meteorological_features(aggregate, metadata, settings).drop(columns='dataset')


def local_rule_columns(frame, test=False):
    """Remove multi-station terminology from single-station rule summaries."""
    frame = frame.rename(columns={'support_macro': 'support', 'confidence_macro': 'confidence',
        'lift_macro': 'lift', 'observed_confidence_macro': 'observed_confidence',
        'global_pass': 'station_pass'})
    return frame.reindex(columns=TEST_COLUMNS if test else RULE_COLUMNS)


def _identified(frame, identity):
    for key, value in identity.items():
        if key in frame and not frame.empty and not frame[key].eq(value).all():
            raise ValueError(f'Inconsistent local-rule identity: {key}')
        frame[key] = value
    return frame


def run_local_rules(root, settings=RuleSettings(), output=None, validation_only=False,
                    frozen_validation=None, horizons=(1, 2, 3), data_root=None):
    """Discover independently per station, or confirm a frozen validation list."""
    root = Path(root).resolve()
    horizons = tuple(horizons)
    if not horizons or len(set(horizons)) != len(horizons) or not set(horizons) <= {1, 2, 3}:
        raise ValueError('Request distinct horizons from {1, 2, 3}')
    if validation_only and frozen_validation is not None:
        raise ValueError('Choose validation-only discovery or frozen-list test confirmation')
    if not validation_only and frozen_validation is None:
        raise ValueError('Freeze validation rules first; supply --frozen-validation to confirm them')
    output = Path(output).resolve() if output is not None else root/'explainability'/(
        'local_rules_validation' if validation_only else 'local_rules')
    sources = Sources()
    selected = current_local_runs(root, sources)
    frozen = None
    if frozen_validation is not None:
        frozen_validation = Path(frozen_validation).resolve()
        if output == frozen_validation:
            raise ValueError('Test confirmation must not overwrite the frozen validation directory')
        frozen = sources.json(frozen_validation/'manifest.json')
        if (not frozen['validation_only'] or frozen['settings'] != asdict(settings)
                or frozen['horizons'] != list(horizons)
                or frozen['implementation_sha256'] != implementation_hashes()):
            raise ValueError('Frozen local rules use different settings, horizons or implementation')
        for name, digest in frozen['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Inputs changed since local validation selection: {name}')
        for name, digest in frozen['artifact_sha256'].items():
            if hashlib.sha256((frozen_validation/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Frozen local validation artifact changed: {name}')
    output.mkdir(parents=True, exist_ok=True)
    aggregates = {name: [] for name in ('validation_candidates', 'validation_by_station',
        'selected_validation', 'meteorological_features', 'test_rules', 'test_by_station')}
    records, written = [], []
    for run in selected.itertuples():
        metadata, databases, n_training = load_saved_local_fold(
            root, run, sources, include_test=not validation_only, data_root=data_root)
        for horizon in horizons:
            year = int(run.dataset_params_test_year)
            identity = {'station': run.dataset, 'test_year': year, 'horizon': horizon,
                'run_code': run.code, 'model_name': 'transformer',
                'selection_name': 'TimeSelectionLayer', 'model_scope': 'local', 'seed': int(run.seed)}
            features = local_meteorological_features(root, run, horizon, metadata,
                                                     sources, settings, n_training)
            names = features.feature.tolist()
            valid = databases['valid', horizon]
            features = features.assign(threshold_physical=features.variable.map(valid['thresholds']))
            if frozen is None:
                candidates, by_station, rules, counts = discover(valid, names, settings)
                candidates, rules = local_rule_columns(candidates), local_rule_columns(rules)
                by_station = by_station.reindex(columns=STATION_COLUMNS)
                counts = {**dict(frequent=0, budgeted=0, qualified=0, selected=0), **counts}
            else:
                previous = frozen_validation/run.dataset/str(year)/f'h{horizon}'
                candidates = sources.csv(previous/'validation_candidates.csv')
                by_station = sources.csv(previous/'validation_by_station.csv')
                rules = sources.csv(previous/'selected_validation.csv')
                old_features = sources.csv(previous/'meteorological_features.csv')
                if old_features.feature.tolist() != names:
                    raise ValueError('The frozen local meteorological feature subset changed')
                np.testing.assert_allclose(old_features.threshold_physical,
                    features.threshold_physical, rtol=0, atol=1e-8)
                record = next(r for r in frozen['folds'] if r['station'] == run.dataset
                              and r['test_year'] == year and r['horizon'] == horizon)
                counts = {key: record[key] for key in ('frequent', 'budgeted', 'qualified', 'selected')}
            destination = output/run.dataset/str(year)/f'h{horizon}'
            destination.mkdir(parents=True, exist_ok=True)
            for name, frame in [('validation_candidates', candidates), ('validation_by_station', by_station),
                                ('selected_validation', rules), ('meteorological_features', features)]:
                frame = _identified(frame, identity)
                path = destination/f'{name}.csv'
                frame.to_csv(path, index=False)
                written.append(path)
                aggregates[name].append(frame)
            record = {**identity, **counts, 'meteorological_features': len(features),
                'output_threshold_physical': valid['output_threshold'],
                'validation_cases': len(valid['cases']), 'training_cases': n_training}
            if not validation_only:
                test, by_station = confirm(rules, databases['test', horizon], names, settings)
                test = local_rule_columns(test, test=True)
                by_station = by_station.reindex(columns=STATION_COLUMNS)
                for name, frame in [('test_rules', test), ('test_by_station', by_station)]:
                    frame = _identified(frame, identity)
                    path = destination/f'{name}.csv'
                    frame.to_csv(path, index=False)
                    written.append(path)
                    aggregates[name].append(frame)
                record.update(test_station_pass=int(test.station_pass.sum()),
                    test_confirmed=int(test.confirmed.sum()), test_cases=len(databases['test', horizon]['cases']))
            records.append(record)
            print(f'{run.dataset} {year} H{horizon}: {counts}; '
                  f'test confirmed={record.get("test_confirmed", "not scored")}', flush=True)
    for name, frames in aggregates.items():
        if frames:
            path = output/f'{name}.csv'
            pd.concat(frames, ignore_index=True).to_csv(path, index=False)
            written.append(path)
    for name, frame in [('selected_models', selected), ('fold_summary', pd.DataFrame(records))]:
        path = output/f'{name}.csv'
        frame.to_csv(path, index=False)
        written.append(path)
    manifest = {'settings': asdict(settings), 'validation_only': validation_only,
        'horizons': list(horizons), 'model_scope': 'local TTransformer independently fitted at each station',
        'model_selection': 'TTransformer fixed by author; current validation-selected configuration per station/fold',
        'frozen_validation_directory': str(frozen_validation) if frozen is not None else None,
        'antecedents': 'at least two meteorological variables on distinct days; all historical ET0 excluded',
        'thresholds': 'station-specific physical medians fitted using that station training windows only',
        'ranking': 'same discovery, support/confidence, proper-subpattern and persistence gains, and redundancy pruning as global rules; one station per database',
        'test': 'only frozen validation-selected pairs; failures retained; no cross-station confirmation claimed',
        'n_reference_fits': len(selected), 'folds': records,
        'implementation_sha256': implementation_hashes(), 'source_sha256': sources.hashes,
        'artifact_sha256': {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in written}}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest
