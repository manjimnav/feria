"""Dated SAGRA inputs and causal, training-fitted outlier cleaning."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd

FEATURES = ['tmed', 'tmax', 'tmin', 'hrmed', 'hrmax', 'hrmin',
            'rsg', 'vvmed', 'vvmax', 'p', 'target_et0']
PROTOCOL_VERSION = 'sagra_rolling_v1'


def preprocess_station(path):
    """Keep the first source record per calendar day; never fit cleaning globally."""
    data = pd.read_csv(path, sep=';', decimal=',', encoding='latin1')
    dates = pd.to_datetime(data['Data'], dayfirst=True, errors='raise').dt.normalize()
    data.columns = [re.sub('[^a-z]', '', re.sub(r'[\(\[].*?[\)\]]', '', c.lower()))
                    for c in data.columns]
    data = data.rename(columns={'et': 'target_et0'})
    data['date'] = dates
    duplicate_days = int(data.date.duplicated().sum())
    data = data.drop_duplicates('date', keep='first').sort_values('date')
    data = data.set_index('date')[FEATURES].apply(pd.to_numeric, errors='raise')
    original_rows = len(data)
    data = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq='D'))
    data.index.name = 'date'
    data.insert(0, 'year', data.index.year)
    report = {'station': Path(path).stem, 'duplicate_days_removed': duplicate_days,
              'missing_days_inserted': len(data) - original_rows,
              'rows': len(data), 'start': str(data.index.min().date()),
              'end': str(data.index.max().date())}
    return data.reset_index(), report


def clean_fold(train, valid, test, threshold):
    """Fit z-scores on raw training values, flag once, then forward-fill causally.

    No backward fill: unresolved leading values remain missing. The scaler is
    fitted after cleaning. The missing mask also identifies imputed targets.
    """
    if threshold <= 0:
        raise ValueError('zscore_threshold must be positive')
    train = train.replace([np.inf, -np.inf], np.nan)
    mean, std = train.mean(), train.std(ddof=0)
    joined = pd.concat([train, valid, test]).replace([np.inf, -np.inf], np.nan)
    if not joined.index.is_monotonic_increasing or joined.index.has_duplicates:
        raise ValueError('Cleaning requires unique ordered disjoint partitions')
    difference = joined.sub(mean).abs()
    outliers = difference.div(std.replace(0, np.nan)).gt(threshold)
    outliers |= difference.gt(0) & std.eq(0)
    missing = joined.isna() | outliers
    cleaned = joined.mask(outliers).ffill()
    reports = {}
    for name, part in [('train', train), ('valid', valid), ('test', test)]:
        reports[name] = {'outlier_values': int(outliers.loc[part.index].sum().sum()),
                         'missing_or_outlier_values': int(missing.loc[part.index].sum().sum()),
                         'target_values_filled': int((missing.loc[part.index, 'target_et0'] &
                           cleaned.loc[part.index, 'target_et0'].notna()).sum())}
    reports['zscore_mean'], reports['zscore_std'] = mean.to_dict(), std.to_dict()
    reports['zscore_threshold'] = float(threshold)
    return tuple(cleaned.loc[p.index].copy() for p in (train, valid, test)), missing, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/sagra'))
    parser.add_argument('--output', type=Path, default=Path('data/processed_sagra_v1'))
    args = parser.parse_args()
    reports = []
    for path in sorted(args.source.glob('SAGRA_*.csv')):
        data, report = preprocess_station(path)
        destination = args.output / path.stem
        destination.mkdir(parents=True, exist_ok=True)
        data.to_csv(destination / 'data.csv', index=False, date_format='%Y-%m-%d')
        reports.append(report)
    if not reports:
        raise ValueError('No SAGRA station CSVs found')
    (args.output / 'preprocessing_report.json').write_text(json.dumps(reports, indent=2))
    print(pd.DataFrame(reports).to_string(index=False))


if __name__ == '__main__':
    main()
