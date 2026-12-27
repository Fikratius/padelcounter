"""Stream experimental point-end proposals from four-camera Twin observations.

The event model is symmetric between halves. The separate frozen Twin outcome
model estimates the physical winning side at the proposed end, never a team or
a score. The 5 Hz windows and quiet-period confirmation use only released packets.
No decision at EOF. Output scores are uncalibrated and never score eligible.
The field p rates the end only. nearProbability rates the physical side.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from . import plai_twin_outcome as outcome
from .plai_live import GAP, probability

MODEL = 'plai-twin-events-v1'
# At 50 Hz the 210-sample outcome window ends 1.2 s after the candidate.
# A further 60 samples confirm the drop in activity, making total lag 2.6 s.
HISTORY = 150 + outcome.POST
CONFIRM = 60
STRIDE = 10
FEATURES = 16
SIDE_MARGIN = .01
RAY_FIELDS = {'camera', 'side', 'origin', 'direction', 'angularSigma', 'observationId',
              'provenance', 'readyAt'}


def activity(row, previous, old_players):
    """Ball evidence and anonymous foot motion. No player or team identities."""
    rays = row['candidates']
    usable = bool(rays) and len({r['side'] for r in rays}) == 1
    pair = usable and len({r['camera'] for r in rays}) == 2
    motion = 0.
    if usable:
        old = {r['camera']: r['direction'] for r in previous}
        for r in rays:
            if r['camera'] in old:
                delta = math.dist(r['direction'], old[r['camera']])
                motion = max(motion, min(1., delta * outcome.FPS))
    speed = []
    if 'players' in row:
        players = row['players']
        if (set(players) != {'t', 'readyAt', 'players'} or players['t'] != row['t']
                or not row['t'] <= players['readyAt'] <= row['readyAt']
                or len(players['players']) > 4
                or any(set(p) != {'observed', 'xy', 'side'} or p['side'] not in (-1, 1)
                       or not isinstance(p['observed'], bool) or len(p['xy']) != 2
                       or not all(map(math.isfinite, p['xy'])) for p in players['players'])):
            raise ValueError('unavailable feet')
        feet = [p for p in players['players'] if p['observed']]
        if old_players and 0 < row['t'] - old_players['t'] <= .21:
            for p in feet:
                distances = [math.dist(p['xy'], q['xy']) for q in old_players['players']
                             if q['observed'] and q['side'] == p['side']]
                if distances:
                    speed.append(min(1., min(distances) / .8))
    return usable, pair, motion, sum(speed)


def timing(values):
    # Use light compression for sparse ray counts. Feet are sampled at 5 Hz.
    context = np.asarray(values, float)
    before, last, after, late = np.split(context, [100, 150, HISTORY])
    # Require moving rays in the 3 s prefix and a recent sighting. Disappearance
    # alone is insufficient for an award: even a long gap may be occlusion.
    active = (context[:150, 0].sum() >= 5 and last[:, 0].any()
              and context[:150, 2].sum() > 0 and context[150:, 0].sum() <= 1)

    def stats(a):
        mean = a.mean(axis=0)
        return np.r_[np.log1p(10 * mean[:3]), mean[3] * 2.5]
    return np.concatenate([stats(a) for a in (before, last, after, late)]), bool(active)


def windows(stream):
    """Read each frame once. Candidate time and ready time share source origin."""
    rows, values = deque(maxlen=HISTORY+CONFIRM), deque(maxlen=HISTORY+CONFIRM)
    old_players = None
    with stream.open() as f:
        header = json.loads(next(f, "{}"))
        if (header.get('clockId') != 'twin-pixels' or header.get('schema') != 'swoosh-rays-v1'
                or header.get('fps') != outcome.FPS or not 0 <= header.get('start', -1) < math.inf):
            raise ValueError('expected 50 Hz Twin observations')
        for i, line in enumerate(f):
            row = json.loads(line)
            if (set(row)-{'t','readyAt','candidates','players'}
                    or not abs(row['t']-header['start']-i/outcome.FPS) < 1e-6
                    or not abs(row['readyAt']-row['t']-.2) < 1e-6
                    or len(row['candidates']) > 8
                    or any(set(r)-RAY_FIELDS or r['readyAt'] != row['readyAt'] or r['provenance'] != 'input_ray'
                           or r['side'] not in (-1,1) or len(r['direction']) != 3
                           or not all(map(math.isfinite, r['direction'])) for r in row['candidates'])):
                raise ValueError('invalid observation stream')
            values.append(activity(row, rows[-1]['candidates'] if rows else [], old_players))
            if 'players' in row:
                old_players = row['players']
            rows.append(row)
            if len(rows) == HISTORY+CONFIRM and i % STRIDE == 0:
                t = row['t'] - (outcome.POST+CONFIRM)/outcome.FPS - outcome.ORIGIN
                x, n = outcome.features(list(rows)[:HISTORY])
                u, active = timing(values)
                yield t, row['readyAt']-outcome.ORIGIN, u, x, n, active


def proposals(samples, gate, margin=SIDE_MARGIN):
    """Use the first supported release, suppress repeats after publication."""
    last = -math.inf
    for t, ready, event, near, observed, active in samples:
        if not active or observed < 5 or event < gate or t-last < GAP-1e-6:
            continue
        last = t
        side = None if abs(near-.5) < margin else ('near' if near > .5 else 'far')
        yield dict(t=round(float(t), 4), availableAt=round(float(ready), 4), side=side,
                   p=round(float(event), 6), nearProbability=round(float(near), 6),
                   observedTicks=int(observed), scoreEligible=False)


def predict(model, stream):
    side = model['outcome']
    if (model.get('schema') != MODEL or model.get('scoreEligible') is not False
            or side.get('schema') != outcome.MODEL or side.get('scoreEligible') is not False):
        raise ValueError('unknown experimental model')
    weights = np.asarray(model['timing'], float)
    near = np.asarray(side['coefficients'], float)
    if (not 0 < model['gate'] < 1 or model.get('sideMargin') != SIDE_MARGIN
            or weights.shape != (FEATURES+1,) or near.shape != (21,)
            or not np.isfinite(weights).all() or not np.isfinite(near).all()):
        raise ValueError('invalid frozen parameters')
    near = np.r_[0., near]
    samples = ((t, ready, probability(weights, u), probability(near, v), n, active)
               for t, ready, u, v, n, active in windows(stream))
    yield from proposals(samples, model['gate'], model['sideMargin'])


def training(root, labels, clip, start):
    if (clip, start) not in outcome.TRAIN and (clip, start) not in [r[:2] for r in outcome.MORE]:
        raise ValueError('unapproved training clip')
    stream = root/f'rig-{clip}-{start}'/'optical.jsonl'
    with stream.open() as f:
        header = json.loads(next(f, "{}"))
    if header['matchId'] != f'plai-{clip}-{start}' or header['start'] != start:
        raise ValueError('unexpected training source')
    t, ready, x, _, n, active = map(np.asarray, zip(*windows(stream)))
    annotations = json.loads((labels/f'456242{clip}.json').read_text())
    ends = np.array([a['t'] for a in annotations if a.get('kind','point') == 'point'
                     and t[0] <= a['t'] <= t[-1]])
    if not len(ends) or not np.all(np.diff(ends) > 0):
        raise ValueError('missing or invalid training events')
    distance = np.min(abs(t[:, None] - ends), axis=1)
    # Restrict negatives to reviewed neighbourhoods. Other portions of a
    # recording can contain unlabelled points.
    mask = active & (distance <= 8)
    return dict(t=t, ready=ready, x=x, n=n, ends=ends, active=active,
                data=(x[mask], distance[mask] <= 2))


def linear(parts):
    from sklearn.linear_model import LogisticRegression
    x, y = [np.concatenate(group) for group in zip(*(p['data'] for p in parts))]
    if not y.any() or y.all():
        raise ValueError("both labelled endings and negative examples required")
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .15)
    # Adjacent grid samples are strongly correlated.
    estimator = LogisticRegression(C=.015, class_weight='balanced').fit((x-mean)/scale, y)
    coef = estimator.coef_[0]/scale
    return np.r_[estimator.intercept_[0] - coef@mean, coef]


def counts(part, values, gate):
    # One-to-one matches. Distant proposals outside reviewed neighbourhoods
    # remain unassessed. They are still emitted by the streaming algorithm.
    samples = zip(part['t'], part['ready'], values, np.zeros(len(values)), part['n'], part['active'])
    seen, extra = set(), 0
    for proposal in proposals(samples, gate):
        delta = abs(part['ends']-proposal['t'])
        i = int(delta.argmin())
        if delta[i] <= 2 and i not in seen:
            seen.add(i)
        elif delta[i] <= 8:
            extra += 1
    return np.array([len(seen), extra, len(part['ends'])-len(seen)])


def fit(root, labels, *, extra=None):
    parts, groups = {}, {}
    for key,clip,start,folder in outcome.sources(root, extra):
        parts[key] = training(folder, labels, clip, start)
        groups[key] = clip
    scores = {}
    for clip, part in parts.items():
        weights = linear([v for k, v in parts.items() if groups[k] != groups[clip]])
        scores[clip] = probability(weights, part['x'])

    def objective(gate):
        hit, extra, miss = sum(counts(v, scores[k], gate) for k,v in parts.items())
        return 2*hit/(2*hit + extra + miss)
    # A small fixed grid. Prefer the stricter gate on ties.
    gate = max([.7,.65,.6,.55,.5,.45,.4], key=objective)
    folds = {k:counts(v, scores[k], gate).tolist() for k,v in parts.items()}
    return dict(schema=MODEL, gate=gate, sideMargin=SIDE_MARGIN, localHitExtraMiss=folds,
                timing=linear(parts.values()).tolist(), outcome=outcome.fit(root, labels, extra=extra),
                scoreEligible=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest='mode', required=True)
    for mode, names in [('fit', ('root','labels','model')), ('predict', ('model','stream','out'))]:
        cmd = modes.add_parser(mode)
        if mode == 'fit':
            cmd.add_argument('--extra', type=Path)
        for name in names:
            cmd.add_argument(name, type=Path)
    args = ap.parse_args()
    if args.mode == 'fit':
        model = fit(args.root, args.labels, extra=args.extra)
        with args.model.open('x') as f:
            json.dump(model, f, allow_nan=False, indent=2)
        print(outcome.digest(args.model), model['gate'], model['localHitExtraMiss'])
    else:
        model = json.loads(args.model.read_text())
        with args.out.open('x') as f:
            for row in predict(model, args.stream):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == '__main__':
    main()
