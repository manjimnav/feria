"""Reproducible TSL -> SHAP -> sequential-pattern analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import get_feature_names
from .experiment import ExperimentInstance
from .model import get_model, get_selected_idxs
from .sequential_patterns import (build_sequences, fit_binary_thresholds,
    prefixspan, score_patterns, shap_filter, validate_patterns)


def _shap_array(explainer, x):
    values = explainer.shap_values(x)
    if isinstance(values, list):
        return np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.ndim == 2:
        values = values[:, :, None]
    return values


def analyze_saved_run(run_directory, output_directory, horizon=3,
        cumulative_shap=.9, minimum_support=.2, minimum_confidence=.7,
        max_pattern_length=3, max_gap=7, maximum_patterns=2000,
        background_size=256,
        require_tsl=True):
    """Analyze a validation-selected repeated run without retraining it."""
    import shap

    run_directory, output = Path(run_directory), Path(output_directory)
    metadata = json.loads((run_directory / 'metadata.json').read_text())
    parameters = metadata['parameters']
    if require_tsl and parameters['selection']['name'] != 'TimeSelectionLayer':
        raise ValueError('The sequential pipeline requires a TSL-selected model')
    experiment = ExperimentInstance(parameters)
    experiment.read_data()
    train, valid, test = experiment.preprocess_data()
    model = get_model(parameters, experiment.label_idxs, experiment.values_idxs,
                      input_size=(len(experiment.model_input_idxs) //
                                  int(parameters['dataset']['params']['seq_len'])))
    model.load_weights(str(run_directory / 'model_weights'))
    experiment.model = model
    names = get_feature_names(experiment.data, parameters)[experiment.model_input_idxs]
    local_selected = (sorted(get_selected_idxs(model, names))
                      if 'TimeSelectionLayer' in parameters['selection']['name']
                      else list(range(len(names))))
    train_x, train_y = experiment.data_train
    valid_x, valid_y = valid
    test_x, test_y = test
    rng = np.random.default_rng(parameters.get('seed', 123))
    background = train_x[rng.choice(len(train_x), min(background_size, len(train_x)), replace=False)]
    explainer = shap.GradientExplainer(model, background)
    # Rank features with SHAP computed on the training partition. Validation is
    # reserved for pattern discovery and test for confirmation.
    train_shap_all = _shap_array(explainer, train_x)
    valid_shap_all = _shap_array(explainer, valid_x)
    test_shap_all = _shap_array(explainer, test_x)
    horizon_index = int(horizon) - 1
    train_shap = train_shap_all[:, :, horizon_index]
    valid_shap, test_shap = valid_shap_all[:, :, horizon_index], test_shap_all[:, :, horizon_index]
    retained = shap_filter(local_selected, train_shap, cumulative_shap)
    thresholds = fit_binary_thresholds(train_x, names)
    seq_len = int(parameters['dataset']['params']['seq_len'])
    valid_sequences, valid_maps = build_sequences(valid_x, names, retained, thresholds, seq_len)
    test_sequences, test_maps = build_sequences(test_x, names, retained, thresholds, seq_len)
    candidates = prefixspan(valid_sequences, minimum_support, max_pattern_length,
                            max_gap, maximum_patterns)
    target_threshold = float(np.median(train_y[:, horizon_index]))
    valid_prediction = model.predict(valid_x, verbose=0)[:, horizon_index]
    test_prediction = model.predict(test_x, verbose=0)[:, horizon_index]
    valid_outcome = np.where(valid_prediction > target_threshold, 'high', 'low')
    test_outcome = np.where(test_prediction > target_threshold, 'high', 'low')
    discovery = validate_patterns(candidates, valid_sequences, valid_maps,
        valid_outcome, valid_shap, minimum_confidence, max_gap)
    confirmed = []
    if not discovery.empty:
        unique_rules = discovery.drop_duplicates(['pattern', 'outcome'])
        for outcome, rules in unique_rules.groupby('outcome'):
            pattern_entries = [{'pattern': tuple(pattern)}
                               for pattern in rules.pattern]
            scored = score_patterns(pattern_entries,
                                    test_sequences, test_maps, test_outcome,
                                    test_shap, outcome, max_gap)
            if not scored.empty:
                confirmed.append(scored[
                    (scored.support >= minimum_support) &
                    (scored.confidence >= minimum_confidence)])
    confirmed = pd.concat(confirmed, ignore_index=True) if confirmed else pd.DataFrame()
    if not confirmed.empty:
        maximum = confirmed.mean_absolute_shap.max()
        normalized = confirmed.mean_absolute_shap / maximum if maximum else 0
        confirmed['combined_score'] = np.sqrt(confirmed.support * normalized)
        confirmed = confirmed.sort_values(
            ['contradiction', 'combined_score', 'confidence'],
            ascending=[True, False, False]).reset_index(drop=True)
    identifiers = {'dataset': parameters['dataset']['name'],
        'test_year': int(parameters['dataset']['params']['test_year']),
        'model': parameters['model']['name'],
        'selection': parameters['selection']['name'],
        'seed': int(parameters.get('seed', 123)), 'horizon': int(horizon),
        'run_code': run_directory.name}
    pattern_columns = ['pattern', 'length', 'support', 'support_count',
        'confidence', 'lift', 'mean_absolute_shap', 'mean_signed_shap',
        'sum_shap', 'support_weighted_shap', 'contradiction', 'outcome',
        'combined_score']
    for frame in (discovery, confirmed):
        if frame.empty:
            for column in pattern_columns:
                frame[column] = pd.Series(dtype=float if column not in
                    ('pattern', 'outcome', 'contradiction') else object)
        for key, value in identifiers.items():
            frame[key] = value
    output.mkdir(parents=True, exist_ok=True)
    discovery.to_csv(output / 'validation_patterns.csv', index=False)
    confirmed.to_csv(output / 'test_patterns.csv', index=False)
    pd.DataFrame({'feature': names, 'tsl_selected': np.isin(np.arange(len(names)), local_selected),
                  'shap_retained': np.isin(np.arange(len(names)), retained),
                  'training_mean_absolute_shap': np.mean(abs(train_shap), axis=0)
                  }).to_csv(output / 'feature_filter.csv', index=False)
    specification = {**identifiers, 'sequence_unit': 'forecast origin',
        'event_unit': 'one observed calendar day', 'event_order': 'oldest to newest',
        'item_semantics': 'physical variable plus exact lag and training-median low/high state',
        'pattern_event_constraint': 'at most one item per day; strict later-day order',
        'gap_semantics': f'0 to {max_gap} intervening days',
        'discretization': 'per-variable median fitted on training windows',
        'outcome': f'model prediction H{horizon} above/below training-target median',
        'discovery_partition': 'validation', 'confirmation_partition': 'test',
        'minimum_support': minimum_support, 'minimum_confidence': minimum_confidence,
        'maximum_pattern_length': max_pattern_length,
        'maximum_discovered_patterns': maximum_patterns,
        'shap_filter': f'cumulative {cumulative_shap:.0%} training mean absolute SHAP after '
                       f'{parameters["selection"]["name"]}',
        'combined_score': 'sqrt(support * normalized mean absolute SHAP)',
        'contradiction': 'signed SHAP direction opposes predicted outcome class'}
    (output / 'semantics.json').write_text(json.dumps(specification, indent=2))
    np.save(output / 'training_shap.npy', train_shap)
    np.save(output / 'validation_shap.npy', valid_shap)
    np.save(output / 'test_shap.npy', test_shap)
    return discovery, confirmed
