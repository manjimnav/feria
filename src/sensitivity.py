"""Controlled TSL regularization sweep with architecture fixed per fold."""
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd

from .analysis import best_per_fold, load_results
from .experiment import ExperimentInstance


def run_regularization_sensitivity(result_root,
        coefficients=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
        seeds=(123, 456, 789)):
    root = Path(result_root)
    results = load_results(root / 'results.csv')
    # Includes every configured embedded-TSL architecture: Dense, LSTM, TCN and
    # Transformer. TFT remains a NoSelection baseline because it already has an
    # internal variable-selection network with different semantics.
    results = results[results.selection_name.eq('TimeSelectionLayer')]
    chosen = best_per_fold(results)
    destination = root / 'regularization_sensitivity'
    destination.mkdir(parents=True, exist_ok=True)
    result_file = destination / 'results.csv'
    completed = pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    for row in chosen.itertuples():
        base = json.loads((root / 'runs' / row.code / 'metadata.json').read_text())['parameters']
        for coefficient in coefficients:
            for seed in seeds:
                parameters = deepcopy(base)
                parameters['selection']['params']['regularization'] = float(coefficient)
                parameters['seed'] = int(seed)
                experiment = ExperimentInstance(parameters, destination / 'runs')
                if experiment.code in completed.get('code', pd.Series(dtype=str)).tolist():
                    continue
                metrics = experiment.run()
                metrics['fixed_architecture_tuning_code'] = row.code
                completed = pd.concat([completed, metrics], ignore_index=True)
                temporary = result_file.with_suffix('.tmp')
                completed.to_csv(temporary, index=False)
                temporary.replace(result_file)
    return completed
