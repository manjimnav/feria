"""Paper-ready aggregate tables derived from raw run and prediction artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS = ['mean_absolute_error', 'root_mean_squared_error', 'r2',
           'training_time_seconds', 'test_inference_ms_per_origin',
           'peak_python_memory_bytes', 'model_parameters',
           'n_selected_features', 'percentage_retained']


def seed_summary(results, confidence=0.95):
    keys = ['dataset', 'dataset_params_test_year', 'model_name', 'selection_name']
    rows = []
    for group_key, group in results.groupby(keys, dropna=False):
        row = {**dict(zip(keys, group_key)), 'n_seeds': group.seed.nunique()}
        for metric in METRICS:
            if metric not in group:
                continue
            values = group[metric].dropna().to_numpy(float)
            mean = values.mean()
            sem = stats.sem(values) if len(values) > 1 else np.nan
            radius = stats.t.ppf((1 + confidence) / 2, len(values) - 1) * sem if len(values) > 1 else np.nan
            row.update({f'{metric}_mean': mean,
                        f'{metric}_sd': values.std(ddof=1) if len(values) > 1 else np.nan,
                        f'{metric}_ci_lower': mean - radius,
                        f'{metric}_ci_upper': mean + radius})
        rows.append(row)
    return pd.DataFrame(rows)


def horizon_metrics(results, run_root):
    rows = []
    root = Path(run_root)
    for run in results.itertuples():
        predictions = pd.read_csv(root / run.code / 'test_predictions.csv')
        for horizon, group in predictions.groupby('horizon'):
            error = group.y_true - group.y_pred
            rows.append({'dataset': run.dataset, 'test_year': int(run.dataset_params_test_year),
                'model': run.model_name, 'selection': run.selection_name,
                'seed': int(getattr(run, 'seed', 123)), 'horizon': int(horizon),
                'mae': abs(error).mean(), 'rmse': np.sqrt((error ** 2).mean()),
                'n': len(group), 'code': run.code})
    return pd.DataFrame(rows)


def export_paper_artifacts(result_root):
    """Export the masks and reproducibility files formerly built in the notebook."""
    from tqdm.auto import tqdm

    from .analysis import load_results
    from .figures import figure_selection_mask

    root = Path(result_root)
    best = load_results(root / 'analysis' / 'best_per_fold.csv')
    best['Model'] = best.model_name + ' / ' + best.selection_name
    best.to_csv(root / 'best_per_fold.csv', index=False)
    figures = root / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    selected = best[best.selection_name.eq('TimeSelectionLayer')]
    for run in tqdm(selected.itertuples(), total=len(selected),
                    desc='Máscaras TSL', unit='modelo', dynamic_ncols=True):
        figure_selection_mask(run, figures / f'mask_{run.code}.png')

    configurations = []
    for run in best.itertuples():
        metadata = json.loads((root / 'runs' / run.code / 'metadata.json').read_text())
        configurations.append({'code': run.code, 'parameters': metadata['parameters']})
    (root / 'best_configurations.json').write_text(
        json.dumps(configurations, indent=2), encoding='utf-8')

    artifacts = ['best_per_fold.csv', 'best_configurations.json']
    for folder in (root / 'analysis', figures, root / 'explainability'):
        if folder.exists():
            artifacts.extend(str(path.relative_to(root)) for path in folder.rglob('*')
                             if path.is_file())
    manifest = pd.DataFrame({'artifact': sorted(artifacts)})
    manifest.to_csv(root / 'paper_artifact_manifest.csv', index=False)
    return manifest
