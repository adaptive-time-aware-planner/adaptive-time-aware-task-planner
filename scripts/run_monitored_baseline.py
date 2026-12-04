"""Launch a monitored baseline with repository and optional CLARK import paths."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', choices=('edf_monitor', 'cpm_monitor', 'clark'))
    parser.add_argument('--clark-root', type=Path, default=Path('.external/clark'))
    parser.add_argument('--negative-tail-fallback', action='store_true',
                        help='CLARK only: retry an initial NoPlan excluding negative Gaussian tail mass without renormalization')
    parser.add_argument('--fallback-log', default='logs/clark_negative_tail.jsonl')
    args, extra = parser.parse_known_args()
    if args.negative_tail_fallback and args.policy != 'clark':
        parser.error('--negative-tail-fallback requires clark')
    if any(x == '--scheduler-policy' or x.startswith('--scheduler-policy=') for x in extra):
        parser.error('Select the policy using the positional argument')
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    paths = [str(root), str(root / 'src')]
    if args.policy == 'clark':
        external = args.clark_root.resolve()
        if not (external / 'clark_repo/clark/rmpyl_clark.py').exists():
            parser.error('Run scripts/baselines/setup_clark.py first, or supply --clark-root')
        paths += [str(external), str(external / 'clark_repo')]
    env['PYTHONPATH'] = os.pathsep.join(paths + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    env['CLARK_NEGATIVE_TAIL_FALLBACK'] = '1' if args.negative_tail_fallback else '0'
    env['CLARK_FALLBACK_LOG'] = str(Path(args.fallback_log).resolve())
    policy = 'rcp' if args.policy == 'clark' else args.policy
    return subprocess.call([sys.executable, str(root / 'src/dag_bayesian.py'),
                            '--scheduler-policy', policy, *extra], cwd=root, env=env)

if __name__ == '__main__':
    sys.exit(main())
