"""Mine informative meteorological rules shared by all SAGRA stations on CPU."""
import argparse
from src.network_rules import RuleSettings, run_network_rules


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root',default='results/SAGRA/rolling_v1')
    parser.add_argument('--output')
    parser.add_argument('--validation-only',action='store_true')
    parser.add_argument('--frozen-validation',help='Score the existing validation-selected rules without reselection')
    parser.add_argument('--minimum-confidence-gain',type=float,default=.05)
    parser.add_argument('--minimum-persistence-gain',type=float,default=.02)
    args=parser.parse_args()
    settings=RuleSettings(minimum_confidence_gain=args.minimum_confidence_gain,
                          minimum_persistence_gain=args.minimum_persistence_gain)
    run_network_rules(args.result_root,settings,output=args.output,validation_only=args.validation_only,
                      frozen_validation=args.frozen_validation)


if __name__=='__main__':
    main()
