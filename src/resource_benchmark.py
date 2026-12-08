"""Rerun validation-selected configurations with uniform resource instrumentation."""
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd

from .analysis import best_per_fold, load_results
from .experiment import ExperimentInstance


def run_resource_benchmark(result_root):
    root = Path(result_root)
    selected = best_per_fold(load_results(root / 'results.csv'))
    output = root / 'resource_benchmark'
    output.mkdir(parents=True, exist_ok=True)
    result_file = output / 'results.csv'
    completed = pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    for row in selected.itertuples():
        metadata = json.loads((root / 'runs' / row.code / 'metadata.json').read_text())
        parameters = deepcopy(metadata['parameters'])
        parameters['benchmark_source_code'] = row.code
        experiment = ExperimentInstance(parameters, output / 'runs')
        if experiment.code in completed.get('code', pd.Series(dtype=str)).tolist():
            continue
        metrics = experiment.run()
        completed = pd.concat([completed, metrics], ignore_index=True)
        temporary = result_file.with_suffix('.tmp')
        completed.to_csv(temporary, index=False)
        temporary.replace(result_file)
    return completed
