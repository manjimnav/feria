"""Training-set SHAP for any saved pooled global forecasting model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .global_experiment import prepare_global_fold
from .model import get_model
from .sequential_patterns import shap_filter


def _shap_array(explanation, x=None):
    values = (explanation.shap_values(x) if x is not None
              else getattr(explanation, 'values', explanation))
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.ndim == 2:
        values = values[:, :, None]
    return values


def _make_explainer(model, background, tensorflow_model):
    import shap
    if tensorflow_model:
        return shap.GradientExplainer(model, background), True
    try:
        return shap.Explainer(model, background), False
    except (TypeError, ValueError):
        return shap.Explainer(model.predict, background, algorithm='permutation'), False


def analyze_global_training_shap(run_directory, output_directory, horizon=3,
                                 cumulative_shap=.9, background_size=256):
    """Explain all station training windows using one pooled training background."""
    run_directory, output = Path(run_directory), Path(output_directory)
    metadata = json.loads((run_directory / 'metadata.json').read_text())
    parameters = metadata['parameters']
    dataset = parameters['dataset']['params']
    stations, seq_len = metadata['stations'], int(dataset['seq_len'])
    prepared = prepare_global_fold(metadata.get('data_root', 'data/processed_sagra_v1'),
        stations, int(dataset['test_year']), seq_len=seq_len,
        pred_len=int(dataset['pred_len']), shift=int(dataset['shift']),
        train_years=int(dataset['train_years']),
        alignment_seq_len=int(dataset['alignment_seq_len']),
        zscore_threshold=float(dataset['zscore_threshold']))
    input_indexes = np.asarray(metadata['input_indexes'], dtype=int)
    names = np.asarray(metadata['features'])
    tensorflow_model = parameters['model']['params']['type'] == 'tensorflow'
    if tensorflow_model:
        model = get_model(parameters, metadata['label_idxs'], metadata['values_idxs'],
                          input_size=len(input_indexes) // seq_len)
        model.load_weights(str(run_directory / 'model_weights'))
    else:
        model = joblib.load(run_directory / 'model.joblib')

    if parameters['selection']['name'].startswith('TimeSelectionLayer'):
        selected_names = set(metadata['selected_features'])
        selected = np.flatnonzero(np.isin(names, list(selected_names)))
    else:
        selected = input_indexes
    horizon_index = int(horizon) - 1
    if not 0 <= horizon_index < int(dataset['pred_len']):
        raise ValueError('Requested SHAP horizon is outside the forecast range')
    rng = np.random.default_rng(int(parameters['seed']))
    output.mkdir(parents=True, exist_ok=True)
    pooled_train = np.concatenate([
        prepared['windows'][station]['train'][0][0][:, input_indexes]
        for station in stations])
    background = pooled_train[rng.choice(len(pooled_train),
        min(background_size, len(pooled_train)), replace=False)]
    explainer, uses_shap_values = _make_explainer(
        model, background, tensorflow_model)

    rows, all_shap = [], []
    for station in stations:
        train_full = prepared['windows'][station]['train'][0][0]
        train_x = train_full[:, input_indexes]
        explanation = (explainer if uses_shap_values else explainer(train_x))
        values = _shap_array(explanation, train_x if uses_shap_values else None)
        expanded = np.zeros((len(train_x), len(names), values.shape[-1]))
        expanded[:, input_indexes, :] = values
        station_shap = expanded[:, :, horizon_index]
        np.save(output / f'training_shap_{station}.npy', station_shap)
        all_shap.append(station_shap)
        importance = np.mean(np.abs(station_shap), axis=0)
        for feature, value in zip(names, importance):
            rows.append({'dataset': station, 'feature': feature,
                         'training_mean_absolute_shap': value,
                         'horizon': int(horizon)})
    combined = np.concatenate(all_shap)
    retained = shap_filter(selected, combined, cumulative_shap)
    importance = np.mean(np.abs(combined), axis=0)
    for index, (feature, value) in enumerate(zip(names, importance)):
        rows.append({'dataset': 'ALL_STATIONS', 'feature': feature,
            'training_mean_absolute_shap': value, 'horizon': int(horizon),
            'tsl_selected': index in selected, 'shap_retained': index in retained})
    result = pd.DataFrame(rows)
    result['tsl_selected'] = result.get('tsl_selected', False).fillna(
        result.feature.isin(names[selected]))
    result['shap_retained'] = result.get('shap_retained', False).fillna(
        result.feature.isin(names[retained]))
    result['test_year'] = int(dataset['test_year'])
    result['seed'] = int(parameters['seed'])
    result['model'] = parameters['model']['name']
    result['selection'] = parameters['selection']['name']
    result['run_code'] = metadata['code']
    result.to_csv(output / 'training_shap_importance.csv', index=False)
    return result
