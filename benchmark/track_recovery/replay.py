"""Read measured, single-camera centres in time order and emit search hints."""
import argparse
import json
import sys
from collections import deque

from .model import HISTORY, SearchCentres


def replay(rows, *, width, height, fps):
    if (width, height, fps) != (1920, 1080, 30):
        raise ValueError('expected one 1920x1080 source sampled at 30 Hz')
    predictor = SearchCentres()
    history = deque(maxlen=HISTORY)
    previous = -1
    for row in rows:
        if (not isinstance(row, dict) or type(row.get('frame')) is not int
                or row['frame'] <= previous):
            raise ValueError('expected strictly increasing integer frame indices')
        if row['frame'] != previous + 1:
            history.clear()
        previous = row['frame']
        if row.get('availableFrame', previous) != previous:
            # A track retrospectively fitted to later frames is not a live input.
            history.clear()
            continue
        history.append(row)
        for hint in predictor.propose(list(history), width=width, height=height, fps=fps):
            yield dict(hint, asOfFrame=previous, trackId=row['trackId'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('fps', 'height', 'width'):
        p.add_argument('--'+field, type=float, required=True)
    opts = p.parse_args()
    for event in replay(map(json.loads, sys.stdin), **vars(opts)):
        print(json.dumps(event, allow_nan=False))
