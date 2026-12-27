"""Experimental winner probabilities from four pixel streams, outside the referee.

Fit once on a fixed set of clips. Predict on every tick of the 5 Hz assessment
grid without knowing the ends of points. An independent review can later sample
these predictions at annotated times. No threshold authorizes awarding points.
"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

TRAIN = (('152', 330), ('154', 310), ('232', 1290))
MORE = (('152',600,850), ('154',570,890), ('232',1080,1170))
MODEL = 'plai-twin-side-v1'
# All clips in this run have PTS 0.066 for their first decoded source image.
ORIGIN = .066
FPS = 50
POST = 60


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(rows):
    """Antisymmetric features. Near minus far in three consecutive periods."""
    def stats(series):
        observations, stereo, low, high, forward, rear, pairs = [], [], [], [], [], [], []
        for row in series:
            rays = row['candidates']
            sign = 0
            if rays and len({r['side'] for r in rays}) == 1:
                sign = -rays[0]['side']
                vertical = np.mean([r['direction'][2] for r in rays])
                low.append(sign * (vertical < -.04))
                high.append(sign * (vertical > .10))
                stereo.append(sign * (len({r['camera'] for r in rays}) == 2))
            observations.append(sign)
            if 'players' in row:
                feet = row['players']['players']
                # Use only paired observations on BOTH sides. Missing positions
                # are not evidence that the missing players retreated or lost.
                if all(sum(p['side'] == s and p['observed'] for p in feet) == 2 for s in (-1,1)):
                    pairs.append(sum(-p['side'] * abs(p['xy'][0]-5) for p in feet))
                    forward.append(sum(-p['side'] for p in feet if abs(p['xy'][1]-10) < 4))
                    rear.append(sum(-p['side'] for p in feet if abs(p['xy'][1]-10) > 7))
        def avg(x):
            return sum(x)/max(1,len(x))
        values = [sum(x)/len(series) for x in (observations, stereo, low, high)]
        return [*values, avg(forward), avg(rear), avg(pairs)], sum(map(abs,observations))

    blocks = (rows[:100], rows[100:150], rows[150:])
    parts = [stats(part) for part in blocks]
    return np.concatenate([v for v,_ in parts]), sum(n for _,n in parts)


def windows(file):
    history = deque(maxlen=150+POST)
    with file.open() as f:
        header = json.loads(next(f))
        if (header.get('clockId') != 'twin-pixels' or header.get('schema') != 'swoosh-rays-v1'
                or header.get('fps') != FPS):
            raise ValueError('not a 50 Hz Twin pixel recording')
        for i, line in enumerate(f):
            row = json.loads(line)
            if (set(row)-{'t','readyAt','candidates','players'}
                    or not abs(row['t']-header['start']-i/FPS) < 1e-6
                    or not abs(row['readyAt']-row['t']-.2) < 1e-6
                    or any(r['readyAt'] != row['readyAt'] or r['provenance'] != 'input_ray'
                           or r['side'] not in (-1,1) for r in row['candidates'])):
                raise ValueError('invalid observation stream')
            history.append(row)
            if len(history) == history.maxlen and i % 10 == 0:
                x, n = features(list(history))
                yield row['t']-POST/FPS-ORIGIN, row['readyAt']-ORIGIN, x, n


def sources(root, extra):
    for code,start in TRAIN:
        yield code,code,start,root
    if extra is not None:
        for code,start,_ in MORE:
            yield f'{code}-{start}',code,start,extra


def fit(root, labels, *, extra=None):
    from sklearn.linear_model import LogisticRegression
    x, y, w, used = [], [], [], {}
    groups = []
    for key,clip,start,folder in sources(root, extra):
        file = folder/f'rig-{clip}-{start}'/'optical.jsonl'
        annotations = labels/f'456242{clip}.json'
        with file.open() as f:
            h = json.loads(next(f))
        if h['matchId'] != f'plai-{clip}-{start}' or h['start'] != start:
            raise ValueError('unexpected clip')
        samples = list(windows(file))
        seen = set()
        for row in json.loads(annotations.read_text()):
            if row['side'] is None or row.get('kind','point') != 'point':
                continue
            t,_,v,n = min(samples, key=lambda s:abs(s[0]-row['t']))
            if abs(t-row['t']) > .101 or n < 5:
                continue
            if t in seen or row['side'] not in ('near','far'):
                raise ValueError('invalid or repeated point')
            seen.add(t)
            groups.append(clip)
            x.append(v)
            y.append(int(row['side']=='near'))
            w.append({'high':1.,'medium':.55}[row['confidence']])
        used[key] = dict(count=len(seen), inputSha256=digest(file), labelsSha256=digest(annotations))
    if set(y) != {0,1} or not all(used[code]['count'] for code,_ in TRAIN):
        raise ValueError('insufficient examples across source clips')
    x = np.stack(x)
    # A sign reversal swaps the two halves. Forbid learning a bias towards
    # the near team from the small, unbalanced collection of selected clips.
    y, w, groups = map(np.asarray, (y, w, groups))

    def coefficients(keep):
        scale = np.maximum(.05, np.sqrt(np.mean(x[keep]**2, axis=0)))
        lr = LogisticRegression(fit_intercept=False, C=.05)
        lr.fit(x[keep]/scale, y[keep], sample_weight=w[keep])
        return lr.coef_[0]/scale

    model = dict(schema=MODEL, coefficients=coefficients(slice(None)).tolist(),
                 training=used, trainingPoints=len(y), scoreEligible=False)
    if extra is not None:
        # Both excerpts of the held-out video are excluded together, including
        # when estimating feature scales. Count ties as abstentions.
        model['grouped'] = {}
        for code,_ in TRAIN:
            test = groups == code
            margins = x[test] @ coefficients(~test)
            model['grouped'][code] = dict(
                total=int(test.sum()), near=int(y[test].sum()),
                answered=int((margins != 0).sum()),
                correct=int(((2*y[test]-1)*margins > 0).sum()))
    return model


def predict(model, stream):
    if model.get('schema') != MODEL or model.get('scoreEligible') is not False:
        raise ValueError('unknown trial model')
    for t,ready,x,n in windows(stream):
        z = float(x @ model['coefficients'])
        yield dict(estimateAt=round(t,4), availableAt=round(ready,4), observedTicks=n,
                   nearProbability=round(float(1/(1+np.exp(-z))),6) if n >= 5 else None,
                   scoreEligible=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest='mode',required=True)
    for mode, fields in [('fit',('root','labels','model')),('predict',('model','stream','out'))]:
        sub = commands.add_parser(mode)
        for name in fields:
            sub.add_argument(name,type=Path)
    args = ap.parse_args()
    if args.mode == 'fit':
        model = fit(args.root,args.labels)
        with args.model.open('x') as f:
            json.dump(model,f,indent=2,allow_nan=False)
        print(model['trainingPoints'], digest(args.model))
    else:
        model = json.loads(args.model.read_text())
        with args.out.open('x') as f:
            for row in predict(model,args.stream):
                print(json.dumps(row,allow_nan=False),file=f)
        print(digest(args.model),digest(args.stream),digest(args.out))


if __name__ == '__main__':
    main()
