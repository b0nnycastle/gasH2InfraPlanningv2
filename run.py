import argparse
from src.scenarios.runner import run_scenario, run_suite

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='Baseline YAML or a suite YAML (see README)')
    p.add_argument('--sweep', help='Sweep YAML (grid)')
    p.add_argument('--mc', help='Monte-Carlo YAML')
    p.add_argument('--lhs', help='LHS YAML')
    p.add_argument('--risk', help='Risk YAML (price axes to test)')
    p.add_argument('--n', type=int, default=None, help='Sample count for MC/LHS')
    p.add_argument('--parallel', action='store_true')
    args = p.parse_args()

    if any([args.sweep, args.mc, args.lhs]):
        run_suite(args.config, sweep_yaml=args.sweep, mc_yaml=args.mc, lhs_yaml=args.lhs,
                  n_samples=args.n, parallel=args.parallel)
    else:
        run_scenario(args.config)

if __name__ == '__main__':
    main()
