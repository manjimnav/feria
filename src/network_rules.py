"""Meteorological rules shared by all SAGRA stations, using saved pooled forecasts.

Discovery, feature filtering and rule ranking use training/validation only. Exact
lag labels make temporal matching an intersection of item masks. Tests score the
frozen validation list, including failures; no forecasting model is loaded.
"""
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import make_windows, split
from .preprocessing import clean_fold


@dataclass(frozen=True)
class RuleSettings:
    minimum_support: float = .20
    minimum_confidence: float = .70
    minimum_confidence_gain: float = .05
    minimum_persistence_gain: float = .02
    minimum_variables: int = 2
    maximum_length: int = 3
    maximum_gap: int = 7
    maximum_candidates: int = 2000
    maximum_rules: int = 20
    coverage_jaccard: float = .95
    cumulative_meteorological_shap: float = .90

    def __post_init__(self):
        if not (0 < self.minimum_support <= 1 and 0 < self.minimum_confidence <= 1
                and 0 <= self.minimum_confidence_gain < 1
                and 0 <= self.minimum_persistence_gain < 1
                and 2 <= self.minimum_variables <= self.maximum_length <= 3
                and self.maximum_gap >= 0 and self.maximum_candidates > 0
                and self.maximum_rules > 0 and 0 < self.coverage_jaccard <= 1
                and 0 < self.cumulative_meteorological_shap <= 1):
            raise ValueError('Invalid shared-rule mining settings')


class Sources:
    def __init__(self):
        self.hashes = {}

    def payload(self, path):
        path = Path(path)
        payload = path.read_bytes()
        self.hashes[str(path.resolve())] = hashlib.sha256(payload).hexdigest()
        return payload

    def csv(self, path, **kwargs):
        import io
        return pd.read_csv(io.BytesIO(self.payload(path)), **kwargs)

    def json(self, path):
        return json.loads(self.payload(path))


def load_saved_fold(root, run, sources):
    """Reproduce saved scaling/windows and verify all dated targets, without TF."""
    root = Path(root)
    run_directory = root / 'global/runs' / run.code
    metadata = sources.json(run_directory / 'metadata.json')
    parameters = metadata['parameters']
    if (parameters['model']['name'] != 'lstm' or
            parameters['selection']['name'] != 'TimeSelectionLayer' or
            metadata['code'] != run.code or
            int(parameters['dataset']['params']['test_year']) != int(run.dataset_params_test_year)):
        raise ValueError('Expected the saved current pooled TLSTM/TSL fit')
    data_root = Path(metadata.get('data_root', 'data/processed_sagra_v1'))
    if not data_root.is_absolute():
        data_root = Path(__file__).resolve().parents[1] / data_root
    mean, scale = np.asarray(metadata['scaler_mean']), np.asarray(metadata['scaler_scale'])
    columns = metadata['columns']
    target = columns.index('target_et0')
    partitions = {name: [] for name in ['train', 'valid', 'test']}
    for station in metadata['stations']:
        frame = sources.csv(data_root / station / 'data.csv', parse_dates=['date'])
        frame['year'] = frame.date.dt.year
        cleaned, _, _ = clean_fold(*split(frame, parameters),
            threshold=parameters['dataset']['params']['zscore_threshold'])
        for i, (name, part) in enumerate(zip(partitions, cleaned)):
            if list(part.columns) != columns:
                raise ValueError('Saved global variable order differs from processed data')
            standardized = pd.DataFrame((part.to_numpy() - mean) / scale,
                                        index=part.index, columns=columns)
            (x, y), origins = make_windows(standardized, metadata['label_idxs'],
                                          parameters, evaluation=i > 0)
            physical_x = (x.reshape(len(x), -1, len(columns)) * scale + mean).reshape(x.shape)
            physical_y = y * scale[target] + mean[target]
            partitions[name].append({'station': station, 'x': physical_x,
                                     'y': physical_y, 'origins': origins})
    training_x = np.concatenate([p['x'] for p in partitions['train']])
    training_y = np.concatenate([p['y'] for p in partitions['train']])
    names = metadata['features']
    if training_x.shape[1] != len(names):
        raise ValueError('The saved feature grid differs from reconstructed windows')
    bases = np.array([feature.rsplit(' t-', 1)[0] for feature in names])
    thresholds = {variable: float(np.median(training_x[:, bases == variable]))
                  for variable in np.unique(bases)}
    databases = {}
    for name in ('valid', 'test'):
        forecast = sources.csv(run_directory / f'{name}_predictions.csv',
                               parse_dates=['origin', 'target_date'])
        if not forecast.code.eq(run.code).all() or not forecast.partition.eq(name).all():
            raise ValueError('Forecast provenance differs from the selected fit')
        for h in (1, 2, 3):
            chunks, cases = [], []
            output_threshold = float(np.median(training_y[:, h - 1]))
            for part in partitions[name]:
                station = part['station']
                rows = forecast[forecast.dataset.eq(station) & forecast.horizon.eq(h)].sort_values('origin')
                if not pd.DatetimeIndex(rows.origin).equals(part['origins']):
                    raise ValueError('Forecast origins differ from reconstructed windows')
                np.testing.assert_allclose(rows.y_true, part['y'][:, h - 1], rtol=0, atol=1e-6)
                if not np.isfinite(rows[['y_pred', 'y_true']].to_numpy()).all():
                    raise ValueError('Non-finite saved forecasts')
                chunks.append(part['x'])
                latest = part['x'][:, names.index('target_et0 t-1')]
                cases.append(pd.DataFrame({'station': station, 'origin': part['origins'],
                    'predicted_high': rows.y_pred.to_numpy() > output_threshold,
                    'latest_high': latest > output_threshold,
                    'observed_high': rows.y_true.to_numpy() > output_threshold}))
            databases[name, h] = {'x': np.concatenate(chunks),
                'cases': pd.concat(cases, ignore_index=True), 'names': names,
                'thresholds': thresholds, 'output_threshold': output_threshold}
    return metadata, databases


def select_meteorological_features(importance, metadata, settings):
    frame = importance[importance.dataset.eq('ALL_STATIONS')].copy()
    frame['variable'] = frame.feature.str.rsplit(' t-', n=1).str[0]
    frame = frame[frame.tsl_selected & frame.variable.ne('target_et0')]
    if set(frame.feature) - set(metadata['selected_features']):
        raise ValueError('SHAP candidates differ from the saved TSL mask')
    frame = frame.sort_values(['training_mean_absolute_shap', 'feature'], ascending=[False, True])
    total = frame.training_mean_absolute_shap.sum()
    if total <= 0:
        raise ValueError('No nonzero meteorological SHAP contribution')
    n = np.searchsorted(frame.training_mean_absolute_shap.cumsum().to_numpy(),
                        settings.cumulative_meteorological_shap * total) + 1
    return frame.head(n).copy()


def item_masks(database, features):
    masks = {}
    for feature in features:
        variable, _ = feature.rsplit(' t-', 1)
        if variable == 'target_et0':
            raise ValueError('Historical ET0 is excluded from rule antecedents')
        values = database['x'][:, database['names'].index(feature)]
        high = values > database['thresholds'][variable]
        masks[feature + '=high'] = high
        masks[feature + '=low'] = ~high
    return masks


def _coordinates(item):
    feature, state = item.rsplit('=', 1)
    variable, lag = feature.rsplit(' t-', 1)
    return variable, int(lag), state


def _station_masks(database):
    return {s: database['cases'].station.eq(s).to_numpy()
            for s in sorted(database['cases'].station.unique())}


def _confidences(mask, classes, stations):
    return np.array([classes[mask & station].mean()
                     if (mask & station).any() else np.nan
                     for station in stations.values()])


def score_rule(pattern, outcome, masks, database, stations=None):
    stations = _station_masks(database) if stations is None else stations
    mask = np.logical_and.reduce([masks[item] for item in pattern])
    high = database['cases'].predicted_high.to_numpy()
    latest = database['cases'].latest_high.to_numpy()
    observed = database['cases'].observed_high.to_numpy()
    classes = high if outcome == 'high' else ~high
    persistence_correct = latest == high
    confidence = _confidences(mask, classes, stations)
    parent_confidences = []
    for size in range(1, len(pattern)):
        for subset in itertools.combinations(pattern, size):
            submask = np.logical_and.reduce([masks[item] for item in subset])
            parent_confidences.append(float(np.mean(_confidences(submask, classes, stations))))
    best_parent = max(parent_confidences, default=np.nan)
    persistence = _confidences(mask, persistence_correct, stations)
    per_station = []
    for i, (station, station_mask) in enumerate(stations.items()):
        selected = mask & station_mask
        n, count = int(station_mask.sum()), int(selected.sum())
        prevalence = float(classes[station_mask].mean())
        opposite = selected & (latest != (outcome == 'high'))
        per_station.append({'station': station, 'n_cases': n,
            'support_count': count, 'support': count / n,
            'confidence': float(confidence[i]),
            'lift': float(confidence[i] / prevalence) if prevalence else np.nan,
            'persistence_agreement': float(persistence[i]),
            'persistence_gain': float(confidence[i] - persistence[i]),
            'opposite_latest_count': int(opposite.sum()),
            'opposite_latest_confidence': float(classes[opposite].mean()) if opposite.any() else np.nan,
            'observed_confidence': float((observed[selected] == (outcome == 'high')).mean()) if count else np.nan})
    frame = pd.DataFrame(per_station)
    opposite_count = int(frame.opposite_latest_count.sum())
    opposite_correct = (frame.opposite_latest_count * frame.opposite_latest_confidence.fillna(0)).sum()
    summary = {'support_macro': float(frame.support.mean()),
        'support_min': float(frame.support.min()),
        'confidence_macro': float(frame.confidence.mean()),
        'confidence_min': float(frame.confidence.min()) if frame.confidence.notna().all() else np.nan,
        'lift_macro': float(frame.lift.mean()),
        'confidence_gain': float(frame.confidence.mean() - best_parent),
        'best_simpler_confidence': best_parent,
        'persistence_agreement': float(frame.persistence_agreement.mean()),
        'persistence_gain': float(frame.persistence_gain.mean()),
        'persistence_gain_min': float(frame.persistence_gain.min()),
        'observed_confidence_macro': float(frame.observed_confidence.mean()),
        'opposite_latest_count': opposite_count,
        'opposite_latest_confidence': float(opposite_correct / opposite_count) if opposite_count else np.nan}
    return summary, frame, mask


def discover(database, features, settings):
    masks = item_masks(database, features)
    stations = _station_masks(database)
    items = [item for item, mask in masks.items()
             if min(mask[s].mean() for s in stations.values()) >= settings.minimum_support]
    items.sort(key=lambda item: (-_coordinates(item)[1], item))
    frequent = []
    for size in range(2, settings.maximum_length + 1):
        for pattern in itertools.combinations(items, size):
            coords = [_coordinates(item) for item in pattern]
            if len({c[0] for c in coords}) < settings.minimum_variables:
                continue
            lags = [c[1] for c in coords]
            if len(set(lags)) != len(lags) or any(a - b > settings.maximum_gap + 1 for a,b in zip(lags,lags[1:])):
                continue
            mask = np.logical_and.reduce([masks[item] for item in pattern])
            supports = [mask[s].mean() for s in stations.values()]
            if min(supports) >= settings.minimum_support:
                frequent.append((pattern, float(np.mean(supports))))
    frequent.sort(key=lambda p: (-p[1], len(p[0]), p[0]))
    rows, station_frames, coverages = [], [], {}
    for pattern, _ in frequent[:settings.maximum_candidates]:
        for outcome in ('low', 'high'):
            summary, station, mask = score_rule(pattern, outcome, masks, database, stations)
            identity = hashlib.sha256(json.dumps([pattern, outcome]).encode()).hexdigest()[:16]
            rows.append({'rule_id': identity, 'pattern': repr(pattern), 'outcome': outcome,
                         'length': len(pattern), **summary})
            station['rule_id'] = identity
            station_frames.append(station)
            coverages[identity] = mask
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        return candidates, pd.DataFrame(), candidates.copy(), {'frequent': len(frequent), 'budgeted': 0}
    qualified = candidates[
        candidates.confidence_min.ge(settings.minimum_confidence) &
        candidates.confidence_gain.ge(settings.minimum_confidence_gain) &
        candidates.persistence_gain.ge(settings.minimum_persistence_gain)].copy()
    qualified = qualified.sort_values(['confidence_min', 'confidence_gain', 'persistence_gain',
        'support_macro', 'length', 'pattern'], ascending=[False, False, False, False, True, True])
    chosen, families, selected_masks = [], set(), []
    for row in qualified.itertuples():
        pattern = ast_pattern(row.pattern)
        family = (row.outcome, tuple(sorted((_coordinates(i)[0],_coordinates(i)[2]) for i in pattern)))
        if family in families:
            continue
        mask = coverages[row.rule_id]
        if any(outcome == row.outcome and np.count_nonzero(mask & other) /
               np.count_nonzero(mask | other) >= settings.coverage_jaccard
               for outcome, other in selected_masks):
            continue
        families.add(family)
        selected_masks.append((row.outcome, mask))
        chosen.append(row.rule_id)
        if len(chosen) >= settings.maximum_rules:
            break
    selected = qualified.set_index('rule_id').loc[chosen].reset_index() if chosen else qualified.head(0)
    selected['validation_rank'] = np.arange(1, len(selected) + 1)
    return candidates, pd.concat(station_frames, ignore_index=True), selected, {
        'frequent': len(frequent), 'budgeted': min(len(frequent), settings.maximum_candidates),
        'qualified': len(qualified), 'selected': len(selected)}


def ast_pattern(pattern):
    import ast
    return tuple(ast.literal_eval(pattern)) if isinstance(pattern, str) else tuple(pattern)


def confirm(selected, database, features, settings):
    masks = item_masks(database, features)
    rows, per_station = [], []
    for row in selected.itertuples():
        metrics, stations, _ = score_rule(ast_pattern(row.pattern), row.outcome, masks, database)
        passes = stations.support.ge(settings.minimum_support) & stations.confidence.ge(settings.minimum_confidence)
        global_pass = bool(passes.all())
        informative = bool(metrics['confidence_gain'] >= settings.minimum_confidence_gain and
                           metrics['persistence_gain'] >= settings.minimum_persistence_gain)
        rows.append({'rule_id': row.rule_id, 'pattern': row.pattern, 'outcome': row.outcome,
            'length': row.length, 'validation_rank': row.validation_rank, **metrics,
            'stations_passing': int(passes.sum()), 'stations_total': len(stations),
            'global_pass': global_pass, 'informative_pass': informative,
            'confirmed': global_pass and informative})
        stations['rule_id'] = row.rule_id
        stations['passes_support_confidence'] = passes
        per_station.append(stations)
    return pd.DataFrame(rows), (pd.concat(per_station, ignore_index=True) if per_station else pd.DataFrame())


def run_network_rules(root, settings=RuleSettings(), output=None, validation_only=False,
                      frozen_validation=None):
    root = Path(root)
    output = Path(output) if output is not None else root / 'explainability/network_rules'
    output.mkdir(parents=True, exist_ok=True)
    sources = Sources()
    selected = sources.csv(root / 'explainability/selected_global_models.csv')
    if (not selected.model_name.eq('lstm').all() or not selected.selection_name.eq('TimeSelectionLayer').all()
            or selected.duplicated(['dataset_params_test_year', 'seed']).any()):
        raise ValueError('Expected one saved pooled TLSTM/TSL reference fit per fold')
    tuning = sources.csv(root / 'global/tuning_results.csv', usecols=[
        'code', 'model_name', 'selection_name', 'dataset_params_test_year', 'root_mean_squared_error_valid'])
    tuning = tuning[tuning.model_name.eq('lstm') & tuning.selection_name.eq('TimeSelectionLayer')]
    winners = tuning.loc[tuning.groupby('dataset_params_test_year').root_mean_squared_error_valid.idxmin()]
    current = selected.merge(winners[['dataset_params_test_year','code']].rename(columns={'code':'current'}),
                             on='dataset_params_test_year',validate='one_to_one')
    if len(current) != len(selected) or not current.tuning_code.eq(current.current).all():
        raise ValueError('The explained pooled configurations have been superseded')
    frozen_manifest, frozen_features = None, None
    if frozen_validation is not None:
        frozen_validation = Path(frozen_validation)
        frozen_manifest = sources.json(frozen_validation / 'manifest.json')
        if not frozen_manifest['validation_only'] or frozen_manifest['settings'] != asdict(settings):
            raise ValueError('Frozen validation rules use different mining settings')
        frozen_features = sources.csv(frozen_validation / 'meteorological_features.csv')
    all_candidates, all_validation, all_selected, all_test, all_test_station = [], [], [], [], []
    manifests, feature_rows = [], []
    for run in selected.sort_values('dataset_params_test_year').itertuples():
        metadata, databases = load_saved_fold(root, run, sources)
        year = int(run.dataset_params_test_year)
        for h in (1,2,3):
            importance_path = (root/'explainability/global'/run.model_name/run.selection_name/
                str(year)/f'seed_{int(run.seed)}'/run.code/f'h{h}'/'training_shap_importance.csv')
            importance = sources.csv(importance_path)
            if not importance.run_code.eq(run.code).all() or not importance.horizon.eq(h).all():
                raise ValueError('The training SHAP summary has stale run identifiers')
            features = select_meteorological_features(importance, metadata, settings)
            identifiers = {'test_year': year, 'horizon': h, 'run_code': run.code}
            chosen_features = features.feature.tolist()
            if frozen_validation is None:
                candidates, station_valid, rules, counts = discover(databases['valid', h], chosen_features, settings)
            else:
                frozen_directory = frozen_validation / str(year) / f'h{h}'
                candidates = sources.csv(frozen_directory / 'validation_candidates.csv')
                station_valid = sources.csv(frozen_directory / 'validation_by_station.csv')
                rules = sources.csv(frozen_directory / 'selected_validation.csv')
                if not rules.run_code.eq(run.code).all() or not rules.horizon.eq(h).all():
                    raise ValueError('Frozen validation rule identities differ')
                frozen_subset = frozen_features[frozen_features.test_year.eq(year) & frozen_features.horizon.eq(h)]
                if frozen_subset.feature.tolist() != chosen_features:
                    raise ValueError('The training-fitted meteorological subset has changed')
                np.testing.assert_allclose(frozen_subset.threshold_physical,
                    frozen_subset.variable.map(databases['valid', h]['thresholds']),rtol=0,atol=1e-8)
                for path, digest in frozen_manifest['source_sha256'].items():
                    if path in sources.hashes and sources.hashes[path] != digest:
                        raise ValueError(f'Inputs changed since rule selection: {path}')
                previous = next(x for x in frozen_manifest['folds'] if x['test_year']==year and x['horizon']==h)
                counts = {k:previous[k] for k in ('frequent','budgeted','qualified','selected')}
            destination = output / str(year) / f'h{h}'
            destination.mkdir(parents=True, exist_ok=True)
            for name, frame in [('validation_candidates', candidates),
                                ('validation_by_station', station_valid), ('selected_validation', rules)]:
                for k,v in identifiers.items():frame[k]=v
                frame.to_csv(destination / f'{name}.csv', index=False)
            # This frozen file is published before the corresponding test scores.
            all_candidates.append(candidates);all_validation.append(station_valid);all_selected.append(rules)
            features = features.assign(**identifiers)
            features['threshold_physical'] = features.variable.map(databases['valid', h]['thresholds'])
            feature_rows.append(features)
            record = {**identifiers, **counts, 'meteorological_features': len(features),
                'output_threshold_physical': databases['valid', h]['output_threshold']}
            if not validation_only:
                test, station_test = confirm(rules, databases['test', h], chosen_features, settings)
                for frame in (test,station_test):
                    for k,v in identifiers.items():frame[k]=v
                test.to_csv(destination/'test_rules.csv',index=False)
                station_test.to_csv(destination/'test_by_station.csv',index=False)
                all_test.append(test);all_test_station.append(station_test)
                record['test_global_pass'] = int(test.global_pass.sum()) if len(test) else 0
                record['test_confirmed'] = int(test.confirmed.sum()) if len(test) else 0
            manifests.append(record)
            print(f'{year} H{h}: {counts}; test confirmed={record.get("test_confirmed", "not scored")}',flush=True)
    for name,frames in [('validation_candidates',all_candidates),('validation_by_station',all_validation),
            ('selected_validation',all_selected),('meteorological_features',feature_rows),
            ('test_rules',all_test),('test_by_station',all_test_station)]:
        if frames:pd.concat(frames,ignore_index=True).to_csv(output/f'{name}.csv',index=False)
    manifest = {'settings': asdict(settings), 'validation_only': validation_only,
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'frozen_validation_directory': str(frozen_validation) if frozen_validation is not None else None,
        'model_scope': 'saved pooled TLSTM; all eight stations represented in training',
        'antecedents': 'at least two meteorological variables on distinct input days; all historical ET0 excluded',
        'ranking': 'training meteorological SHAP; validation support/confidence at every station; gain over proper subsets and persistence; redundancy pruning',
        'test': 'only frozen validation-selected patterns; all station results and failures retained',
        'folds': manifests, 'source_sha256': sources.hashes}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
