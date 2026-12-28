"""Repeat an entire synthetic match with a disjoint seed range.

Generation and evaluation run in separate processes. Only pixels/ is for
detectors. The engine sees optical.jsonl. Never tune on the transfer run.
"""
import argparse
import json
from pathlib import Path

from . import plai_rig_match as rig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--evaluate', nargs=2, metavar=('EVENTS', 'SHA256'))
    args = parser.parse_args()
    rig.FIRST = 131400
    if args.evaluate:
        events, digest = args.evaluate
        print(json.dumps(rig.evaluate(args.root, Path(events), digest), indent=2))
    else:
        rig.render(args.root)


if __name__ == '__main__':
    main()
