"""Fit PLAI 456242152 after 60s and evaluate frozen motion forecast on 456242219."""
import argparse
import json
from pathlib import Path
import subprocess

from .motion import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train', type=Path)
    p.add_argument('test', type=Path)
    p.add_argument('--authorized', action='store_true', required=True,
                   help='confirm processing rights on both recordings and training rights on the first')
    p.add_argument('--train-sha256')
    p.add_argument('--test-sha256')
    p.add_argument('--weights', type=Path)
    try:
        result = run(**vars(p.parse_args()))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        p.error(str(exc) if type(exc) is ValueError else 'local media or file error')
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
