"""Pooled SAGRA experiments using the same models as local forecasting."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time
import tracemalloc

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

from .dataset import feature_columns, get_values_and_labels_index, make_windows, split
from .experiment import ExperimentLauncher
from .model import get_model, get_selected_idxs
from .preprocessing import clean_fold, PROTOCOL_VERSION


def _read_station(root, station):
    data = pd.read_csv(Path(root) / station / 'data.csv', parse_dates=['date'])
    data['year'] = data.date.dt.year
    return data


def _station_parts(data, base_parameters, test_year):
    parameters = deepcopy(base_parameters)
    parameters['dataset']['params']['test_year'] = int(test_year)
    raw = split(data, parameters)
    cleaned, mask, report = clean_fold(
        *raw, threshold=parameters['dataset']['params']['zscore_threshold'])
    return cleaned, mask, report


def _metrics(true, predicted):
    return {'mean_absolute_error': mean_absolute_error(true, predicted),
            'root_mean_squared_error': np.sqrt(mean_squared_error(true, predicted)),
            'mean_absolute_percentage_error': mean_absolute_percentage_error(true, predicted),
            'r2': r2_score(true, predicted)}


def _feature_names(columns, seq_len):
    return np.array([f'{column} t-{lag}' for lag in range(seq_len, 0, -1)
                     for column in columns])


def _input_indexes(columns, parameters):
    names = _feature_names(columns, int(parameters['dataset']['params']['seq_len']))
    declared = parameters['model']['params'].get('input_features')
    if declared is None:
        return np.arange(len(names), dtype=int)
    requested = [item.strip() for item in str(declared).split(',') if item.strip()]
    unknown = sorted(set(requested) - set(columns))
    if not requested or unknown:
        raise ValueError(f'Invalid input_features; unknown columns: {unknown}')
    bases = np.array([name.rsplit(' t-', 1)[0] for name in names])
    return np.flatnonzero(np.isin(bases, requested))


def prepare_global_fold(data_root, stations, test_year, seq_len=30, pred_len=3,
                        shift=3, train_years=5, alignment_seq_len=30,
                        zscore_threshold=3.0):
    """Create windows per station, then fit one scaler on pooled training data."""
    base = {'dataset': {'params': {'train_years': train_years,
        'seq_len': seq_len, 'alignment_seq_len': alignment_seq_len,
        'pred_len': pred_len, 'shift': shift,
        'zscore_threshold': zscore_threshold, 'test_year': int(test_year)}}}
    loaded = {station: _read_station(data_root, station) for station in stations}
    columns = feature_columns(next(iter(loaded.values())))
    if any(feature_columns(data) != columns for data in loaded.values()):
        raise ValueError('All pooled stations must have the same ordered variables')
    label_idxs, values_idxs = get_values_and_labels_index(next(iter(loaded.values())))
    parts = {station: _station_parts(data, base, test_year)
             for station, data in loaded.items()}
    scaler = StandardScaler().fit(pd.concat(
        [parts[station][0][0] for station in stations]).values)
    windows = {}
    for station in stations:
        scaled = tuple(pd.DataFrame(scaler.transform(part.values),
            index=part.index, columns=columns) for part in parts[station][0])
        # Windowing occurs before pooling, so no sequence can cross a station.
        windows[station] = {
            name: make_windows(part, label_idxs, base, evaluation=index > 0)
            for index, (name, part) in enumerate(
                zip(('train', 'valid', 'test'), scaled))}
    return {'stations': list(stations), 'columns': columns,
            'label_idxs': label_idxs, 'values_idxs': values_idxs,
            'parts': parts, 'windows': windows,
            'scaler': scaler, 'parameters': base}


def pooled_partition(prepared, partition, input_indexes=None):
    """Pool complete station windows without changing order within a window."""
    xs, ys, station_labels, origins = [], [], [], []
    for station in prepared['stations']:
        (x, y), dates = prepared['windows'][station][partition]
        xs.append(x if input_indexes is None else x[:, input_indexes])
        ys.append(y)
        station_labels.extend([station] * len(x))
        origins.extend(dates)
    return (np.concatenate(xs), np.concatenate(ys),
            np.asarray(station_labels), pd.DatetimeIndex(origins))


def _prediction_frame(code, partition, prepared, model, mean, std,
                      input_indexes, tensorflow_model):
    rows, inference_time = [], 0.0
    for station in prepared['stations']:
        (x, y), origins = prepared['windows'][station][partition]
        x = x[:, input_indexes]
        start = time.perf_counter()
        predicted = model.predict(x, **({'verbose': 0} if tensorflow_model else {}))
        inference_time += time.perf_counter() - start
        true, predicted = y * std + mean, predicted * std + mean
        pred_len = true.shape[1]
        frame = pd.DataFrame({'code': code, 'partition': partition,
            'dataset': station, 'dataset_params_test_year':
            prepared['parameters']['dataset']['params']['test_year'],
            'origin': np.repeat(origins.to_numpy(), pred_len),
            'horizon': np.tile(np.arange(1, pred_len + 1), len(origins)),
            'y_true': true.reshape(-1), 'y_pred': predicted.reshape(-1)})
        frame['target_date'] = pd.to_datetime(frame.origin) + pd.to_timedelta(
            frame.horizon, unit='D')
        frame['target_imputed'] = prepared['parts'][station][1].loc[
            pd.DatetimeIndex(frame.target_date), 'target_et0'].to_numpy()
        rows.append(frame)
    return pd.concat(rows, ignore_index=True), inference_time


def _atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _hash(identity):
    return hashlib.md5(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _parameter_count(model, tensorflow_model):
    if tensorflow_model:
        return model.count_params()
    if hasattr(model, 'coef_'):
        return np.asarray(model.coef_).size
    if hasattr(model, 'tree_'):
        return model.tree_.node_count
    if hasattr(model, 'estimators_'):
        return sum(estimator.tree_.node_count for estimator in
                   np.ravel(model.estimators_) if hasattr(estimator, 'tree_'))
    return 0


def _selected_indexes(model, parameters, names, input_indexes, tensorflow_model):
    selection = parameters['selection']['name']
    if tensorflow_model and selection.startswith('TimeSelectionLayer'):
        local = sorted(get_selected_idxs(model, names[input_indexes]))
        return input_indexes[local]
    if parameters['model']['name'] == 'lasso':
        importance = np.abs(model.coef_)
        if importance.ndim > 1:
            importance = importance.max(axis=0)
        return input_indexes[importance > 0]
    if hasattr(model, 'feature_importances_'):
        importance = np.asarray(model.feature_importances_)
        return input_indexes[importance > 0]
    return input_indexes


def _run_configuration(prepared, parameters, code, save_directory=None):
    """Fit one configured model on pooled station windows and evaluate by station."""
    parameters = deepcopy(parameters)
    model_type = parameters['model']['params']['type']
    tensorflow_model = model_type == 'tensorflow'
    seed = int(parameters['seed'])
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    names = _feature_names(prepared['columns'],
                           parameters['dataset']['params']['seq_len'])
    input_indexes = _input_indexes(prepared['columns'], parameters)
    train_x, train_y, _, _ = pooled_partition(prepared, 'train', input_indexes)
    valid_x, valid_y, _, _ = pooled_partition(prepared, 'valid', input_indexes)
    # Shuffle whole forecast windows, never time steps within a window. Neural
    # models additionally reshuffle these rows at the start of every epoch.
    permutation = np.random.default_rng(seed).permutation(len(train_x))
    train_x, train_y = train_x[permutation], train_y[permutation]
    model = get_model(parameters, prepared['label_idxs'], prepared['values_idxs'],
                      input_size=len(input_indexes) //
                      int(parameters['dataset']['params']['seq_len']))

    tracemalloc.start()
    start = time.perf_counter()
    if tensorflow_model:
        history = model.fit(train_x, train_y,
            validation_data=(valid_x, valid_y),
            epochs=int(parameters['model']['params'].get('epochs', 100)),
            batch_size=int(parameters['model']['params'].get('batch_size', 32)),
            shuffle=True, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(
                'val_loss', patience=int(parameters['model']['params'].get(
                    'patience', 10)), restore_best_weights=True)])
    else:
        model.fit(train_x, train_y)
        history = None
    training_time = time.perf_counter() - start
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    selected = _selected_indexes(model, parameters, names, input_indexes,
                                 tensorflow_model)
    mean = prepared['scaler'].mean_[prepared['label_idxs']]
    std = prepared['scaler'].scale_[prepared['label_idxs']]
    valid_frame, valid_inference = _prediction_frame(
        code, 'valid', prepared, model, mean, std, input_indexes, tensorflow_model)
    test_frame, test_inference = _prediction_frame(
        code, 'test', prepared, model, mean, std, input_indexes, tensorflow_model)

    station_rows = []
    for partition, frame in (('valid', valid_frame), ('test', test_frame)):
        for station, group in frame.groupby('dataset'):
            common = {'code': code, 'partition': partition, 'dataset': station,
                'dataset_params_test_year':
                    parameters['dataset']['params']['test_year'],
                'seed': seed, 'model_name': parameters['model']['name'],
                'selection_name': parameters['selection']['name']}
            station_rows.append({**common, 'horizon': 'ALL',
                'n_forecasts': len(group), **_metrics(group.y_true, group.y_pred)})
            for horizon, horizon_group in group.groupby('horizon'):
                station_rows.append({**common, 'horizon': f'H{int(horizon)}',
                    'n_forecasts': len(horizon_group),
                    **_metrics(horizon_group.y_true, horizon_group.y_pred)})
    station_frame = pd.DataFrame(station_rows)
    validation_metrics = _metrics(valid_frame.y_true, valid_frame.y_pred)
    test_metrics = _metrics(test_frame.y_true, test_frame.y_pred)
    test_by_station = station_frame[
        station_frame.partition.eq('test') & station_frame.horizon.eq('ALL')]
    row = {'code': code, 'protocol_version': PROTOCOL_VERSION,
        'dataset': 'SAGRA_GLOBAL',
        'dataset_params_test_year': parameters['dataset']['params']['test_year'],
        'model_name': parameters['model']['name'],
        'selection_name': parameters['selection']['name'], 'seed': seed,
        'root_mean_squared_error_valid':
            validation_metrics['root_mean_squared_error'],
        'mean_absolute_error_valid': validation_metrics['mean_absolute_error'],
        **test_metrics,
        'station_macro_rmse': test_by_station.root_mean_squared_error.mean(),
        'station_macro_mae': test_by_station.mean_absolute_error.mean(),
        'training_time_seconds': training_time,
        'validation_inference_time_seconds': valid_inference,
        'test_inference_time_seconds': test_inference,
        'test_inference_ms_per_origin': 1000 * test_inference /
            (len(test_frame) / int(parameters['dataset']['params']['pred_len'])),
        'peak_python_memory_bytes': peak_memory,
        'model_parameters': _parameter_count(model, tensorflow_model),
        'input_dimension': len(input_indexes),
        'n_original_features': len(names),
        'n_selected_features': len(selected),
        'percentage_retained': 100 * len(selected) / len(names),
        'features': names.tolist(),
        'selected_features': names[selected].tolist(),
        'parameters_json': json.dumps(parameters, sort_keys=True),
        'best_epoch': (int(np.argmin(history.history['val_loss']) + 1)
                       if history is not None else np.nan)}

    if save_directory is not None:
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        valid_frame.to_csv(save_directory / 'valid_predictions.csv', index=False)
        test_frame.to_csv(save_directory / 'test_predictions.csv', index=False)
        if tensorflow_model:
            model.save_weights(str(save_directory / 'model_weights'))
        else:
            joblib.dump(model, save_directory / 'model.joblib')
        metadata = {'parameters': parameters, 'code': code,
            'protocol_version': PROTOCOL_VERSION,
            'stations': prepared['stations'], 'columns': prepared['columns'],
            'label_idxs': prepared['label_idxs'],
            'values_idxs': prepared['values_idxs'],
            'input_indexes': input_indexes.tolist(),
            'features': names.tolist(),
            'selected_features': names[selected].tolist(),
            'scaler_mean': prepared['scaler'].mean_.tolist(),
            'scaler_scale': prepared['scaler'].scale_.tolist()}
        (save_directory / 'metadata.json').write_text(
            json.dumps(metadata, indent=2), encoding='utf-8')
    return row, station_frame


def _configured_methods(launcher, models=None, selections=None):
    selected_models = set(models or launcher.model_configuration)
    selected_selections = set(selections or launcher.selection_configuration)
    unknown = selected_models - set(launcher.model_configuration)
    if unknown:
        raise ValueError(f'Unknown global models: {sorted(unknown)}')
    for model_name, definition in launcher.model_configuration.items():
        if model_name not in selected_models:
            continue
        model_definition = deepcopy(definition)
        allowed = model_definition.pop('selection_modes', None)
        for selection_name, selection_definition in launcher.selection_configuration.items():
            if selection_name not in selected_selections:
                continue
            if allowed is not None and selection_name not in allowed:
                continue
            if model_definition['type'] == 'sklearn' and selection_name != 'NoSelection':
                continue
            yield model_name, model_definition, selection_name, deepcopy(selection_definition)


def run_global_rolling(data_root, output_root, stations,
        test_years=(2019, 2020, 2021, 2022), seeds=(123, 456, 789),
        iterations=25, epochs=100, config_path='configuration/SAGRA/',
        models=None, selections=None, seq_len=None):
    """Tune and rerun every configured local model on pooled station windows."""
    data_root, output_root = Path(data_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    tuning_file = output_root / 'tuning_results.csv'
    result_file, station_file = (output_root / 'results.csv',
                                 output_root / 'station_metrics.csv')
    tuning = pd.read_csv(tuning_file) if tuning_file.exists() else pd.DataFrame()
    completed = pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    station_metrics = pd.read_csv(station_file) if station_file.exists() else pd.DataFrame()
    launcher = ExperimentLauncher(config_path,
        save_file=str(output_root / '_launcher_unused.csv'),
        search_type='bayesian', iterations=iterations)
    common_data = deepcopy(next(iter(launcher.data_configuration.values())))
    prepared_cache = {}

    for model_name, model_definition, selection_name, selection_definition in \
            _configured_methods(launcher, models, selections):
        for test_year in test_years:
            data_parameters = deepcopy(common_data)
            if seq_len is not None:
                data_parameters['seq_len'] = int(seq_len)
            data_parameters['test_year'] = int(test_year)
            general = {'dataset': {'name': 'SAGRA_GLOBAL', 'params': data_parameters},
                'selection': {'name': selection_name, 'params': selection_definition},
                'model': {'name': model_name, 'params': deepcopy(model_definition)},
                'seed': 123, 'protocol_version': PROTOCOL_VERSION}
            if model_definition['type'] == 'tensorflow':
                general['model']['params']['epochs'] = int(epochs)

            launcher.optimizer = None
            launcher.suggested_point = None
            for parameters in launcher.search_hyperparameters(general):
                identity = {'stage': 'global_tuning', 'stations': list(stations),
                            'data_root': str(data_root), 'parameters': parameters}
                code = _hash(identity)
                cached = tuning[tuning.get('code', pd.Series(
                    index=tuning.index, dtype=str)).eq(code)]
                if not cached.empty:
                    launcher.register_score(cached)
                    continue
                length = int(parameters['dataset']['params']['seq_len'])
                key = (int(test_year), length)
                if key not in prepared_cache:
                    prepared_cache[key] = prepare_global_fold(
                        data_root, stations, test_year, seq_len=length)
                row, _ = _run_configuration(prepared_cache[key], parameters, code)
                row['stage'] = 'tuning'
                tuning = pd.concat([tuning, pd.DataFrame([row])], ignore_index=True)
                _atomic_csv(tuning.drop_duplicates('code', keep='last'), tuning_file)
                launcher.register_score(pd.DataFrame([row]))

            method_tuning = tuning[
                tuning.dataset_params_test_year.eq(int(test_year)) &
                tuning.model_name.eq(model_name) &
                tuning.selection_name.eq(selection_name)]
            if method_tuning.empty:
                raise RuntimeError(f'No tuning result for {model_name}/{selection_name}/{test_year}')
            winner = method_tuning.loc[method_tuning.root_mean_squared_error_valid.idxmin()]
            winner_parameters = json.loads(winner.parameters_json)
            for seed in seeds:
                parameters = deepcopy(winner_parameters)
                parameters['seed'] = int(seed)
                identity = {'stage': 'global_final', 'stations': list(stations),
                    'data_root': str(data_root), 'tuning_code': winner.code,
                    'parameters': parameters}
                code = _hash(identity)
                if code in completed.get('code', pd.Series(dtype=str)).tolist():
                    continue
                length = int(parameters['dataset']['params']['seq_len'])
                key = (int(test_year), length)
                if key not in prepared_cache:
                    prepared_cache[key] = prepare_global_fold(
                        data_root, stations, test_year, seq_len=length)
                prepared = prepared_cache[key]
                run_directory = output_root / 'runs' / code
                row, current_station = _run_configuration(
                    prepared, parameters, code, run_directory)
                row.update({'stage': 'final', 'tuning_code': winner.code,
                            'data_root': str(data_root)})
                completed = pd.concat([completed, pd.DataFrame([row])], ignore_index=True)
                if not station_metrics.empty:
                    station_metrics = station_metrics[station_metrics.code.ne(code)]
                station_metrics = pd.concat(
                    [station_metrics, current_station], ignore_index=True)
                metadata_path = run_directory / 'metadata.json'
                metadata = json.loads(metadata_path.read_text())
                metadata.update({'data_root': str(data_root),
                                 'tuning_code': winner.code})
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
                _atomic_csv(completed.drop_duplicates('code', keep='last'), result_file)
                _atomic_csv(station_metrics.drop_duplicates(
                    ['code', 'partition', 'dataset', 'horizon'], keep='last'), station_file)
    return completed, station_metrics


def run_loso(data_root, output_root, stations, test_years=(2019, 2020, 2021, 2022),
             seeds=(123, 456, 789), fine_tune=None, epochs=100):
    """Compatibility alias; the implementation is pooled rolling validation."""
    return run_global_rolling(data_root, output_root, stations,
                              test_years=test_years, seeds=seeds, epochs=epochs)
