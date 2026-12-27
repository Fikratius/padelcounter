"""Fit the experimental live model from private PLAI annotations, never 219."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .plai_live import Calibration, LAG, Peaks, VERSION, Windows, moving, probability

# Only reviewed training sources. The evaluation and reserve sets cannot be
# added via a command-line switch or by changing an MP4's name.
SOURCES = ('456242152', '456242154', '456242232')


def vectors(rows):
    window = Windows()
    data = [(window.last, *pair) for row in rows if (pair := window.push(row))]
    if not data:
        raise ValueError('no continuous footage')
    return tuple(map(np.asarray, zip(*data)))


def prepare(arrays, labels):
    t, u, v = arrays
    raw = u
    adjusted = []
    calibration = Calibration()
    for i, row in enumerate(raw):
        if i and t[i]-t[i-1] > .23:
            calibration = Calibration()
        adjusted.append(calibration.step(row))
    u = np.asarray(adjusted)
    if not labels:
        raise ValueError('empty training labels')
    ends = np.asarray([x['t'] for x in labels], dtype=float)
    if (not np.isfinite(ends).all() or (np.diff(ends) < 3).any()
            or ends.min() < t.min()-LAG or ends.max() > t.max()-LAG):
        raise ValueError('invalid or duplicated rally ends')
    sides, weight = [], []
    for row in labels:
        if row.get('kind', 'point') != 'point' or row['side'] not in (None, 'near', 'far'):
            raise ValueError('expected point annotations')
        sides.append({'near': 1, 'far': 0, None: -1}[row['side']])
        quality = {'high': 1., 'medium': .55, 'low': 0.}[row['confidence']]
        if not quality and row['side'] is not None:
            raise ValueError('uncertain winners must be null')
        weight.append(quality)
    delta = abs(t[:, None]-LAG-ends)
    index = delta.argmin(axis=1)
    distance = delta.min(axis=1)
    # Labels cover only selected clips. Never assume the unreviewed rest
    # of a long recording consists of negatives.
    timing = (distance <= .55) | ((distance >= 2) & (distance <= 8))
    classes = np.asarray(sides)
    valid = (classes[index] >= 0) & (distance < .8)
    centre = delta.argmin(axis=0)
    if np.any(delta[centre, np.arange(len(ends))] > .15):
        raise ValueError('annotation crosses a discontinuity')
    return dict(t=t, ends=ends, u=u, raw=raw, v=v, centre=centre, sides=classes,
                timing=(u[timing], (distance[timing] <= .55).astype(int), np.ones(timing.sum())),
                winner=(v[valid], classes[index[valid]], np.asarray(weight)[index[valid]]))


def _linear(parts, name):
    from sklearn.linear_model import LogisticRegression
    x, y, w = [np.concatenate(seq) for seq in zip(*(part[name] for part in parts))]
    if set(y) != {0, 1}:
        raise ValueError('both classes required')
    # Penalize high-variance fits and compensate for more near-side errors
    # being visible. Temporal jitter must not multiply a point's weight.
    w = w / (10 if name == 'winner' else 7)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .14)
    estimator = LogisticRegression(C=.035 if name == 'winner' else .12,
                                   class_weight='balanced', max_iter=500)
    estimator.fit((x-mean)/scale, y, sample_weight=w)
    coef = estimator.coef_[0]/scale
    return np.r_[estimator.intercept_[0]-coef@mean, coef]


def _counts(part, values, threshold):
    peaks = Peaks(threshold)
    ends = part['ends']
    # The selection metric is local to labelled neighbourhoods. Misses
    # remain misses. Do not penalize proposals in unlabelled intervals.
    proposals = []
    for i, (t, value, u) in enumerate(zip(part['t'], values, part['raw'])):
        if i and t-part['t'][i-1] > .23:
            peaks.reset()
        p = peaks.push(t, value, None, moving(u))
        if p is not None:
            proposals.append(p[0]-LAG)
    seen = set()
    extra = 0
    for t in proposals:
        delta = abs(ends-t)
        i = int(delta.argmin())
        if delta[i] <= 2 and i not in seen:
            seen.add(i)
        elif delta[i] <= 8:
            extra += 1
    return np.array([len(seen), extra, len(ends)-len(seen)])


def train(parts, *, neural=False):
    if set(parts) != set(SOURCES):
        raise ValueError('only reviewed training recordings allowed')
    folds = {}
    scores = {}
    for source in SOURCES:
        val = parts[source]
        other = [parts[k] for k in SOURCES if k != source]
        timing = _linear(other, 'timing')
        winner = _linear(other, 'winner')
        scores[source] = probability(timing, val['u'])
        y = val['sides']
        pred = (probability(winner, val['v'][val['centre']]) >= .5).astype(int)
        folds[source] = dict(ends=len(y), labels=int((y >= 0).sum()),
                             near=int((y == 1).sum()), far=int((y == 0).sum()),
                             nearCorrect=int(((y == 1) & (pred == 1)).sum()),
                             farCorrect=int(((y == 0) & (pred == 0)).sum()))
    def objective(threshold):
        hit, extra, miss = sum(_counts(parts[k], scores[k], threshold) for k in SOURCES)
        return 1.5*hit / (1.5*hit+extra+.5*miss)
    gate = max([i/100 for i in range(38, 95, 2)], key=objective)
    for k in SOURCES:
        folds[k]['localHitExtraMiss'] = _counts(parts[k], scores[k], gate).tolist()
    ordered = [parts[k] for k in SOURCES]
    return dict(version=VERSION, timingCalibration='past-90s', threshold=gate, folds=folds, promoted=False,
                optics='wpt' if neural else 'colour',
                timing=_linear(ordered, 'timing').tolist(), winner=_linear(ordered, 'winner').tolist())


def dataset(root, source, *, neural=False):
    from .plai_silent import PINS
    from .plai_optics import observations
    if source not in SOURCES:
        raise ValueError('not an approved training source')
    video = root / (source+'.mp4')
    with video.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != PINS[source][0]:
        raise ValueError('video digest mismatch')
    labels = json.loads((root / (source+'.json')).read_text())
    return prepare(vectors(observations(video, neural=neural)), labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--neural', action='store_true', help='use the frozen WPT detector')
    args = parser.parse_args()
    model = train({s: dataset(args.private_dir, s, neural=args.neural) for s in SOURCES}, neural=args.neural)
    with args.output.open('x') as f:
        json.dump(model, f, allow_nan=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
