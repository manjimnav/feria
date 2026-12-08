"""Resumable end-to-end execution of the reviewer experiment suite."""
import argparse
from pathlib import Path

import yaml

from analyze_reviewer_results import main as analyze
from src.experiment import ExperimentLauncher
from src.explainability_batch import run_explainability_batch
from src.global_experiment import run_global_rolling
from src.repeated_runs import run_repeated_seeds
from src.reporting import export_paper_artifacts
from src.resource_benchmark import run_resource_benchmark
from src.sensitivity import run_regularization_sensitivity


ROOT = Path('results/SAGRA/rolling_v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=25)
    parser.add_argument('--skip-local', action='store_true')
    parser.add_argument('--skip-seeds', action='store_true')
    parser.add_argument('--skip-sensitivity', action='store_true')
    parser.add_argument('--skip-global', action='store_true')
    parser.add_argument('--skip-loso', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--skip-resources', action='store_true')
    parser.add_argument('--skip-explainability', action='store_true')
    args = parser.parse_args()
    if not args.skip_local:
        launcher = ExperimentLauncher('configuration/SAGRA/', str(ROOT / 'results.csv'),
                                      search_type='bayesian', iterations=args.iterations)
        # The launcher is resumable and configuration selection modes prevent
        # applying embedded TSL to baseline architectures.
        launcher.run()
    if not args.skip_seeds:
        run_repeated_seeds(ROOT)
    if not args.skip_sensitivity:
        run_regularization_sensitivity(ROOT)
    if not (args.skip_global or args.skip_loso):
        stations = list(yaml.safe_load(Path('configuration/SAGRA/data_config.yaml').read_text()))
        run_global_rolling('data/processed_sagra_v1', ROOT / 'global', stations,
                           iterations=args.iterations)
    if not args.skip_resources:
        run_resource_benchmark(ROOT)
    if not args.skip_explainability:
        run_explainability_batch(ROOT, seeds=(123, 456, 789, 1011, 2025),
                                 include_global=not (args.skip_global or args.skip_loso))
    analyze(ROOT)
    print('Exportando máscaras TSL, configuraciones y manifiesto del artículo...', flush=True)
    export_paper_artifacts(ROOT)
    print(f'Resultados finales: {ROOT / "paper_artifact_manifest.csv"}', flush=True)


if __name__ == '__main__':
    main()
