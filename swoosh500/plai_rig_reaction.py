"""Provisional player-only reaction peaks for 30/50 Hz twin optical streams.

Train on the same six archived 50 Hz excerpts as plai_reaction. Player packets
are sampled at 5 Hz in either camera mode. No interpolation, ray counts, court
score, serve order, camera identity or absolute time enter either estimator.
Use a fresh process after generating the isolated pixel observations. JSONL
goes to stdout and model provenance goes to stderr.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from . import rig_input
from . import plai_reaction as base

TRAINING_SHA256 = '8e71747812b0d37a9908ae687b046f270fd1ba55f19e1325bfecb0ed1d945473'
BODY = 24
SIDE = (8, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23)


def _observed(path, train_id=None):
    times, ready, rows = [], [], []
    with path.open(encoding='utf8') as stream:
        header = json.loads(stream.readline())
        fps = header['fps']
        if (type(fps) is not int or fps not in (30, 50)
                or header.get('schema') != 'swoosh-rays-v1'
                or not rig_input.valid_clock(header, training=train_id is not None)
                or (train_id is not None and header.get('matchId') != train_id)):
            raise ValueError('Unexpected training clip or optical format')
        step = fps//base.HZ
        previous = -np.inf
        for i, line in enumerate(stream):
            frame = json.loads(line)
            t, at = frame['t'], frame['readyAt']
            if (not abs(t-header['start']-i/fps)<1e-6 or not 0<=t<=at<=t+.5
                    or at<previous or ('players' in frame) != (i%step==0)
                    or set(frame)-{'t','readyAt','players','candidates'}):
                raise ValueError('Missing, late or disordered camera packet')
            previous = at
            if i%step:
                continue
            packet = frame['players']
            players = packet['players']
            if (set(packet) != {'t','readyAt','players'} or packet['t'] != t
                    or not t <= packet['readyAt'] <= at or len(players)>4):
                raise ValueError('Invalid player clock or count')
            sides = [[], []]
            for p in players:
                if (set(p) != {'xy','observed','side'} or type(p['observed']) is not bool
                        or p['side'] not in (-1,1) or len(p['xy']) != 2):
                    raise ValueError('Unexpected player fields')
                x, y = p['xy']
                if not 0<=x<=10 or not 0<=y<=20 or (y-10)*p['side']<=0:
                    raise ValueError('Bad foot coordinates or court half')
                if p['observed']:
                    sides[int(p['side']>0)].append([x,y])
            if max(map(len,sides)) > 2:
                raise ValueError('Too many players on a half')
            times.append(t)
            ready.append(at)
            rows.append([np.asarray(pair,dtype=float).reshape(-1,2) for pair in sides])
    if len(times) <= base.PRE+base.POST:
        raise ValueError('Not enough player packets for a reaction window')
    return np.asarray(times), np.asarray(ready), rows


def features(path, train_id=None):
    """Use the original body windows and antisymmetric side contrasts only."""
    times, ready, pairs = _observed(path, train_id)
    if train_id is not None:
        # Only archived training labels use the original frame-zero clock.
        times = times-base.ORIGIN
    body = np.asarray([[base.body(pair[j], pairs[max(0,i-2)][j], j*2-1)
                        for j in (0,1)] for i,pair in enumerate(pairs)], dtype=np.float32)
    sums = np.cumsum(body, axis=0, dtype=np.float64)
    idx = np.arange(base.PRE,len(times)-base.POST)
    means = [(sums[idx+b]-sums[idx+a])/(b-a) for a,b in
             ((-25,-10),(-10,-4),(-4,1),(1,6),(6,12))]
    means.extend((means[4]-means[1],means[3]-means[2],means[4]-means[2]))
    a,b = np.concatenate(means,axis=-1).astype(np.float32).transpose(1,0,2)
    delta = (a-b).reshape(len(idx),8,BODY)[:,1:5,SIDE].reshape(len(idx),-1)
    return times[idx], ready[idx+base.POST], np.hstack((a+b,abs(a-b))), delta


def _check_training(root):
    labels = {root/'train'/f'456242{ident}.json' for _,ident,_ in base.TRAIN}
    clips = {root/folder/f'rig-{ident}-{start}'/'optical.jsonl'
             for folder,ident,start in base.TRAIN}
    # Fixed order, only the three label files and six player streams.
    combined = b''.join(sha256(p.read_bytes()).digest() for p in sorted(labels|clips))
    if sha256(combined).hexdigest() != TRAINING_SHA256:
        raise ValueError('Expected archived 152/154/232 training clips and labels')


def train(training_root):
    _check_training(training_root)
    data = []
    for folder,ident,start in base.TRAIN:
        clip = f'{ident}-{start}'
        path = training_root/folder/f'rig-{clip}'/'optical.jsonl'
        stream = features(path,'plai-'+clip)
        labels = json.loads((training_root/'train'/f'456242{ident}.json').read_bytes())
        data.append(base.examples(stream,[r for r in labels if r.get('kind','point')=='point']))
    _check_training(training_root)
    return base.learn(data)


def fingerprint(model):
    """Hash the data used at inference, independent of Python pickle metadata."""
    forest, mean, scale, coef = model
    digest = sha256()
    for arr in (mean,scale,coef,forest.classes_):
        digest.update(np.asarray(arr,dtype='<f8').tobytes())
    for tree in forest.estimators_:
        nodes = tree.tree_
        for arr in (nodes.children_left,nodes.children_right,nodes.feature,nodes.threshold,nodes.value):
            digest.update(np.asarray(arr,dtype='<f8').tobytes())
    return digest.hexdigest()


def detect(model, optical):
    stream = features(optical)
    ts, ready, p, near = base.dense(model,stream)
    # With no tracked player motion around the candidate, do not infer a
    # point from the pattern of missing detections alone.
    activity = stream[2][:,:8*BODY].reshape(len(ts),8,BODY)[:,1:4,1]
    p = np.where(activity.max(axis=1)>0,p,0.)
    # base.peaks rounds times. Return exact input ticks and the release time
    # of the last player packet used to confirm that peak.
    location = {round(float(t),4):j for j,t in enumerate(ts)}
    for event in base.peaks((ts,ready,p,near)):
        j = location[event['t']]
        yield dict(event,t=float(ts[j]),availableAt=float(ready[j-base.SHIFT+base.PEAK]))


def peaks(training_root: Path, optical: Path):
    model = train(training_root)
    import sklearn
    print(json.dumps(dict(trainingSha256=TRAINING_SHA256, modelSha256=fingerprint(model),
                          sklearn=sklearn.__version__, numpy=np.__version__,
                          clips=len(base.TRAIN), playersOnly=True, scoreEligible=False)),
          file=sys.stderr)
    yield from detect(model,optical)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training_root',type=Path)
    parser.add_argument('optical',type=Path)
    for row in peaks(**vars(parser.parse_args())):
        print(json.dumps(row,allow_nan=False))
