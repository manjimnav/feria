"""Repeat validation-selected neural configurations with independent seeds."""
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd

from .analysis import best_per_fold, load_results
from .experiment import ExperimentInstance


NEURAL_MODELS = {'dense', 'lstm', 'tcn', 'transformer', 'tft'}


def run_repeated_seeds(result_root, seeds=(123, 456, 789, 1011, 2025)):
    root = Path(result_root)
    tuning = load_results(root / 'results.csv')
    tuning = tuning[tuning.model_name.isin(NEURAL_MODELS)]
    tuning = tuning[tuning.seed.eq(123)] if 'seed' in tuning else tuning
    chosen = best_per_fold(tuning)
    output_root = root / 'seed_runs'
    output_root.mkdir(parents=True, exist_ok=True)
    output_file = output_root / 'results.csv'
    completed = pd.read_csv(output_file) if output_file.exists() else pd.DataFrame()
    for row in chosen.itertuples():
        metadata = json.loads((root / 'runs' / row.code / 'metadata.json').read_text())
        for seed in seeds:
            parameters = deepcopy(metadata['parameters'])
            parameters['seed'] = int(seed)
            experiment = ExperimentInstance(parameters, output_root / 'runs')
            if experiment.code in completed.get('code', pd.Series(dtype=str)).tolist():
                continue
            metrics = experiment.run()
            metrics['tuning_code'] = row.code
            if parameters['model']['params']['type'] == 'tensorflow':
                experiment.model.save_weights(str(output_root / 'runs' /
                                                  experiment.code / 'model_weights'))
            completed = pd.concat([completed, metrics], ignore_index=True)
            temporary = output_file.with_suffix('.tmp')
            completed.to_csv(temporary, index=False)
            temporary.replace(output_file)
    return completed
