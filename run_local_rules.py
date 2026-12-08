"""Mine informative rules independently for each station's local TTransformer."""
import argparse

from src.local_rules import run_local_rules
from src.network_rules import RuleSettings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root', default='results/SAGRA/rolling_v1')
    parser.add_argument('--output')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--frozen-validation', help='Previously frozen local validation-rule directory')
    parser.add_argument('--horizons', nargs='+', type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument('--minimum-confidence-gain', type=float, default=.05)
    parser.add_argument('--minimum-persistence-gain', type=float, default=.02)
    args = parser.parse_args()
    if args.validation_only == bool(args.frozen_validation):
        parser.error('Choose --validation-only or --frozen-validation DIRECTORY')
    settings = RuleSettings(minimum_confidence_gain=args.minimum_confidence_gain,
                            minimum_persistence_gain=args.minimum_persistence_gain)
    run_local_rules(args.result_root, settings, output=args.output,
                    validation_only=args.validation_only, frozen_validation=args.frozen_validation,
                    horizons=args.horizons)


if __name__ == '__main__':
    main()
