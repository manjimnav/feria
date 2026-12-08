"""Run pooled SAGRA sequence models with rolling test years."""
import argparse
from pathlib import Path

import yaml

from src.global_experiment import run_global_rolling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=25,
                        help='Bayesian proposals per model/selection/test fold')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--model', action='append',
                        help='Limit execution to one or more configured models')
    parser.add_argument('--seed', type=int, action='append',
                        help='Repeat for multiple seeds; defaults to 123, 456, 789')
    args = parser.parse_args()
    stations = list(yaml.safe_load(
        Path('configuration/SAGRA/data_config.yaml').read_text()))
    run_global_rolling('data/processed_sagra_v1',
        'results/SAGRA/rolling_v1/global', stations,
        seeds=tuple(args.seed or (123, 456, 789)),
        iterations=args.iterations, epochs=args.epochs,
        models=tuple(args.model) if args.model else None)


if __name__ == '__main__':
    main()
