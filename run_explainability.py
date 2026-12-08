"""Explain saved TTransformer local and TLSTM pooled SAGRA fits with TSL."""
import argparse

from src.explainability_batch import (GLOBAL_MODEL, LOCAL_MODEL, TSL_MODELS,
                                      run_explainability_batch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root', default='results/SAGRA/rolling_v1')
    parser.add_argument('--seed', action='append', type=int,
                        help='First supplied seed identifies the saved fits to explain (default: 123)')
    parser.add_argument('--local-model', choices=TSL_MODELS, default=LOCAL_MODEL,
                        help='Local TSL backbone (default: transformer)')
    parser.add_argument('--global-model', choices=TSL_MODELS, default=GLOBAL_MODEL,
                        help='Pooled TSL backbone (default: lstm)')
    parser.add_argument('--no-global', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    run_explainability_batch(
        args.result_root,
        seeds=tuple(args.seed or (123, 456, 789, 1011, 2025)), force=args.force,
        include_global=not args.no_global, local_model=args.local_model,
        global_model=args.global_model)


if __name__ == '__main__':
    main()
