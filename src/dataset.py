"""Calendar-preserving SAGRA splits and aligned daily forecast windows."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def feature_columns(data):
    return [c for c in data.columns if c not in ('date', 'year')]


def get_values_and_labels_index(data):
    columns = feature_columns(data)
    return ([i for i, c in enumerate(columns) if 'target' in c],
            [i for i, c in enumerate(columns) if 'target' not in c])


def fold_years(data, parameters):
    """Require full calendar training years and validation; last test may be partial."""
    params = parameters['dataset']['params']
    years = int(params['train_years'])
    if years < 1:
        raise ValueError('train_years must be positive')
    start = pd.to_datetime(data.date).min()
    candidates = [int(year) for year in sorted(data.year.unique())
                  if pd.Timestamp(int(year) - years - 1, 1, 1) >= start]
    if not candidates:
        raise ValueError('Not enough calendar history for a fixed training window')
    requested = params.get('test_year')
    if requested is not None:
        if int(requested) not in candidates:
            raise ValueError(f'Test year {requested} has insufficient prior history')
        return [int(requested)]
    return candidates if params.get('crossval', False) else candidates[-1:]


def split(data, parameters):
    params = parameters['dataset']['params']
    test_year, train_years = int(params['test_year']), int(params['train_years'])
    dated = data.copy()
    dated.index = pd.DatetimeIndex(pd.to_datetime(dated.date))
    if dated.index.has_duplicates or not dated.index.is_monotonic_increasing:
        raise ValueError('Run preprocessing: dates must be unique and sorted')
    if not dated.index.equals(pd.date_range(dated.index.min(), dated.index.max(), freq='D')):
        raise ValueError('Run preprocessing: missing dates must be explicit rows')
    columns = feature_columns(dated)
    train_start = pd.Timestamp(test_year - train_years - 1, 1, 1)
    valid_start, test_start = pd.Timestamp(test_year - 1, 1, 1), pd.Timestamp(test_year, 1, 1)
    test_end = pd.Timestamp(test_year + 1, 1, 1)
    parts = tuple(dated.loc[(dated.index >= start) & (dated.index < end), columns]
                  for start, end in [(train_start, valid_start),
                                     (valid_start, test_start), (test_start, test_end)])
    if any(p.empty for p in parts) or parts[0].index.min() != train_start:
        raise ValueError('Incomplete fixed-window fold')
    return parts


def scale(train_df, valid_df, test_df):
    scaler = StandardScaler().fit(train_df.values)
    parts = tuple(pd.DataFrame(scaler.transform(p.values), index=p.index, columns=p.columns)
                  for p in (train_df, valid_df, test_df))
    return (*parts, scaler)


def make_windows(data, label_idxs, parameters, evaluation=False):
    """Origin is the last input date; target date is origin plus horizon days.

    Evaluation uses a common maximum lookback, independent of the trial lookback.
    Existing t-1 lag labels are relative to the first forecast target day.
    """
    params = parameters['dataset']['params']
    length, horizon, shift = (int(params[k]) for k in ('seq_len', 'pred_len', 'shift'))
    alignment = int(params['alignment_seq_len']) if evaluation else length
    if min(length, horizon, shift) < 1 or alignment < length:
        raise ValueError('Invalid window sizes or alignment_seq_len < seq_len')
    values = data.to_numpy(dtype=np.float32)
    xs, ys, origins = [], [], []
    for start in range(alignment, len(data) - horizon + 1, shift):
        if not np.isfinite(values[start - alignment:start + horizon]).all():
            continue
        xs.append(values[start - length:start].reshape(-1))
        ys.append(values[start:start + horizon, label_idxs].reshape(-1))
        origins.append(data.index[start - 1])
    if not xs:
        raise ValueError('No usable forecast windows after causal cleaning')
    return (np.stack(xs), np.stack(ys)), pd.DatetimeIndex(origins)


def windowing(train_scaled, valid_scaled, test_scaled, values_idxs, label_idxs,
              selection_idxs, parameters):
    pairs, origins = [], []
    for part, evaluation in [(train_scaled, False), (valid_scaled, True), (test_scaled, True)]:
        pair, dates = make_windows(part, label_idxs, parameters, evaluation)
        pairs.append((pair[0][:, selection_idxs], pair[1]))
        origins.append(dates)
    data_train = pairs[0]
    if parameters['model']['params']['type'] == 'tensorflow':
        import tensorflow as tf
        batch_size = int(parameters['model']['params'].get('batch_size', 32))
        data_train = tf.data.Dataset.from_tensor_slices(data_train).batch(
            batch_size, drop_remainder=False).cache().prefetch(tf.data.AUTOTUNE)
    return data_train, pairs[1], pairs[2], origins, pairs[0]


def get_feature_names(data, parameters):
    length = int(parameters['dataset']['params']['seq_len'])
    return np.array([f'{column} t-{lag}' for lag in range(length, 0, -1)
                     for column in feature_columns(data)])


def get_model_input_indexes(data, parameters):
    """Map a declared feature subset to flattened variable-lag columns.

    ``input_features`` is a comma-separated list of exact source column names.
    Keeping it scalar avoids confusing a categorical feature list with a numeric
    hyperparameter interval in the existing YAML search format.
    """
    declared = parameters['model']['params'].get('input_features')
    names = get_feature_names(data, parameters)
    if declared is None:
        return np.arange(len(names), dtype=int)
    requested = [name.strip() for name in str(declared).split(',') if name.strip()]
    unknown = sorted(set(requested) - set(feature_columns(data)))
    if not requested or unknown:
        raise ValueError(f'Invalid input_features; unknown columns: {unknown}')
    bases = np.array([name.rsplit(' t-', 1)[0] for name in names])
    return np.flatnonzero(np.isin(bases, requested))
