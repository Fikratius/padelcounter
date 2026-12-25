"""Advisory search centres for a 30 Hz 1920x1080 broadcast. Never observations."""
import json
from pathlib import Path

import numpy as np

STEPS = (1, 3, 6)
HISTORY = 8
SPAN = HISTORY + max(STEPS)
SCHEMA = 'swoosh-search-centres-v1'
H = np.array(STEPS, np.float32)[None, :, None]
SCALE = np.float32(24)


def features(x):
    """Only values available before the gap. No timestamps, IDs or shot labels."""
    vel = np.diff(x, axis=1) / SCALE
    ctr = x[:, -1] / np.array([960., 540.], np.float32) - 1
    return np.concatenate((ctr, np.clip(vel, -6, 6).reshape(len(x), 14)), axis=1)


def linear(x, steps=2):
    return x[:, -1:] + H * (x[:, -1:] - x[:, -1-steps:-steps]) / steps


def predict(model, x):
    if model.get('schema') != SCHEMA or model.get('scoreEligible') is not False:
        raise ValueError('unsupported model')
    x = np.asarray(x, np.float32)
    if x.ndim != 3 or x.shape[1:] != (HISTORY, 2) or not np.isfinite(x).all():
        raise ValueError('expected a batch of eight xy measurements')
    z = features(x)
    for layer in model['layers']:
        z = z @ np.asarray(layer['weight'], np.float32).T + np.asarray(layer['bias'], np.float32)
        if layer['activation'] == 'silu':
            z = z / (1. + np.exp(np.clip(-z, -60, 60)))
        elif layer['activation'] != 'identity':
            raise ValueError('unsupported activation')
    return linear(x) + z.reshape(-1, len(STEPS), 2) * H * SCALE


class SearchCentres:
    """Read eight consecutive measured centres on a single track. Abstain on a cut."""
    def __init__(self, weights=None):
        path = Path(weights) if weights else Path(__file__).with_name('search.json')
        self.model = json.loads(path.read_text(encoding='utf8'))

    def propose(self, rows, *, fps, width, height):
        if ((fps, width, height) != (30, 1920, 1080)
                or not isinstance(rows, (list, tuple)) or len(rows) != HISTORY
                or not all(isinstance(row, dict) for row in rows)):
            return []
        last = rows[-1]
        if type(last.get('trackId')) not in (str, int) or not str(last['trackId']).strip():
            return []
        if type(last.get('frame')) is not int:
            return []
        for i, row in enumerate(rows):
            xy = row.get('xy')
            if (type(row.get('trackId')) is not type(last['trackId'])
                    or not isinstance(xy, (list, tuple)) or len(xy) != 2
                    or any(type(v) not in (int, float) or not 0 <= v < lim
                           for v, lim in zip(xy, (width, height)))
                    or row.get('observed') is not True or row.get('predicted') or row.get('interpolated')
                    or row.get('cut') or row.get('ambiguous') or row.get('trackId') != last['trackId']
                    or type(row.get('frame')) is not int or row['frame'] < 0
                    or row['frame'] != last['frame'] - HISTORY + 1 + i):
                return []
        try:
            x = np.asarray([r['xy'] for r in rows], np.float32)
        except (KeyError, TypeError, ValueError):
            return []
        if x.shape != (8, 2) or not np.all((x >= 0) & (x < [width, height])):
            return []
        coords = predict(self.model, x[None])[0]
        return [dict(kind='search_centre', frame=last['frame'] + h, xy=p.tolist(),
                     observed=False, predicted=True, scoreEligible=False, confirmed=False)
                for p, h in zip(coords, STEPS) if np.all((p >= 0) & (p < [width, height]))]
