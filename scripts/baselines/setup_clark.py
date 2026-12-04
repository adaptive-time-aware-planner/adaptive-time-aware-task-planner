"""Fetch pinned upstream CLARK dependencies into an isolated directory."""
import argparse
from pathlib import Path
import subprocess

SOURCES = {
    'clark_repo': ('phrqas/clark', 'bb22bb97c04b6a2f428e5608b3608781656b2291'),
    'rao': ('qmqmyu/rao-star', 'd66d299b7e33dde3c2fd1554ccb7022843a56aba'),
    'rmpyl': ('phrqas/rmpyl', '1446f1e15a85d1350c4b440a1b1774f271581a00'),
    'pytemporal': ('phrqas/pytemporal', '6ec466b83531a8dff41b7c5b87728374d0ba56ba'),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=Path('.external/clark'))
    args = parser.parse_args()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name, (repo, revision) in SOURCES.items():
        dest = root / name
        if not dest.exists():
            subprocess.run(['git', 'clone', 'https://github.com/' + repo + '.git', str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '--detach', revision], check=True)
        actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:
            raise RuntimeError(f'{dest}: expected {revision}, found {actual}; use a fresh destination')
    patches = {
        'rao/raostar.py': [('np.infty', 'np.inf')],
        'pytemporal/strong_consistency.py': [('from paris import PARIS', 'from .paris import PARIS\nfrom functools import reduce')],
        'pytemporal/paris.py': [('from gurobipy import *', 'import gurobipy\nfrom gurobipy import *')],
    }
    for name, edits in patches.items():
        path = root / name
        text = path.read_text(encoding='utf-8')
        for old, new in edits:
            if new not in text:
                if old not in text:
                    raise RuntimeError(f'Unexpected upstream source: {path}')
                text = text.replace(old, new)
        path.write_text(text, encoding='utf-8')
    patch = Path(__file__).with_name('paris_negative_tail.patch').resolve()
    dest = root / 'pytemporal'
    if 'EXCLUDE_NEGATIVE_TAIL = False' not in (dest / 'paris.py').read_text(encoding='utf-8'):
        subprocess.run(['git', '-C', str(dest), 'apply', str(patch)], check=True)
    print(f'CLARK dependencies prepared in {root}. Install gurobipy and a suitable Gurobi license separately.')

if __name__ == '__main__':
    main()
