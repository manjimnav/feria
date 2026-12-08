"""Launch SAGRA fixed-window experiments from the repository root."""
from src.experiment import ExperimentLauncher
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='Run only this configured model, e.g. persistence')
    parser.add_argument('--iterations', type=int, default=25,
                        help='Bayesian proposals per station/model/selection/fold')
    args = parser.parse_args()
    launcher = ExperimentLauncher('configuration/SAGRA/',
                       save_file='results/SAGRA/rolling_v1/results.csv',
                       search_type='bayesian', iterations=args.iterations)
    if args.model:
        if args.model not in launcher.model_configuration:
            parser.error(f'Unknown model: {args.model}')
        launcher.model_configuration = {args.model: launcher.model_configuration[args.model]}
    launcher.run()
