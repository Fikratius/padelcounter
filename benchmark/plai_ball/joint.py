"""Experimental context at a ball stop. No scores, labels or audio."""
import json
from pathlib import Path

import numpy as np

from benchmark.plai_blind.replay import WEIGHTS, sha
from .tracks import _support


def power(mini):
    """Counts on the two projected court halves. Miniatures already masked."""
    y,x = np.indices((90,160))
    inside = (abs(x-80)<(y*.43+23)) & (y>=19) & (y<78)
    counts = np.zeros((len(mini),2),float)
    for lo in range(1,len(mini),120):
        now = mini[lo-1:lo+120,:,:,0].astype(np.int16)
        moved = np.abs(np.diff(now,axis=0))>22
        for col,area in enumerate((inside & (y>=43),inside & (y<43))):
            counts[lo:lo+len(moved),col] = np.count_nonzero(moved[:,area],axis=1)
    return counts


def bridge(observed, values, hz):
    """Group incomplete flights only with evidence from players across the gap."""
    t = np.flatnonzero(observed)
    if not len(t):
        return [],False,0
    # Allow the two halves to respond a few frames apart.
    floor, high = np.percentile(values,[15,90],axis=0)
    gate = np.maximum([18,9],floor+.35*(high-floor))
    recent = np.zeros_like(values)
    for lag in range(4):
        recent[lag:] = np.maximum(recent[lag:],values[:len(values)-lag])
    active = (recent>=gate).all(axis=1)
    def playing(a,b):
        x = active[int(a*6/hz):int(b*6/hz)+1]
        return len(x)>0 and np.mean(x) >= .5

    boundaries = []
    joined = 0
    for i in np.flatnonzero(np.diff(t)>hz):
        a,b = t[i:i+2]
        if b-a<=3*hz and playing(a,b):
            joined += 1
        else:
            boundaries.append(i+1)
    windows, tail = [],False
    for group in np.split(t,boundaries):
        first,last = int(group[0]),int(group[-1])
        if last-first+1 < hz or len(group)<max(8,round(.35*hz)):
            continue
        if len(observed)-last-1 < hz:
            tail = True
            continue
        # A ball handled between points lacks coordinated motion.
        if not active[int(first*6/hz):int(last*6/hz)+1].any():
            continue
        windows.append((first,last))
    return windows,tail,joined


def segment(scores,mini,cuts,hz):
    values = power(mini)
    edges = sorted({0,len(scores),*cuts})
    windows = []
    joined = 0
    tail = False
    for lo,hi in zip(edges,edges[1:]):
        if hi-lo<2*hz:
            continue
        x = values[int(np.ceil(lo*6/hz)):int(np.ceil(hi*6/hz))].copy()
        x[0]=0
        support,_,_ = _support(scores[lo:hi],hz)
        local,unfinished,merges = bridge(support,x,hz)
        joined += merges
        tail |= unfinished and hi==len(scores)
        windows.extend((lo+a,lo+b,lo) for a,b in local)
    return windows,dict(openTail=tail,bridgedGaps=joined),values


def remap(xy,geometry):
    """Apply the same provisional geometry as the WPT miniature projection."""
    x,y = xy.T
    depth = np.interp(y,[0,geometry['netY'],geometry['baselineY'],539],[19,43,70,89])
    side = 80 + (x-geometry['midX'])*(23+.43*depth)/(180+.55*y)
    return np.column_stack((6*side,6*depth))


def decide(row,ball):
    motion = row['nearVote']
    strong_ball = ball is not None and abs(ball-.5)>=.08
    if row['reason'] not in (None,'weak_vote'):
        return None,row['reason']
    if strong_ball and row['side'] is not None and (motion>=.5)!=(ball>=.5):
        return None,'inconsistent_signals'
    if strong_ball:
        return ('near' if ball>=.5 else 'far'),None
    return row['side'],row['reason']


def combine(votes,windows,scores,values,hz):
    """Retain the player-only vote and abstain on conflicting strong evidence."""
    from benchmark.wpt_rallies import rallies
    model_path = WEIGHTS.with_name('side.json')
    model = json.loads(model_path.read_bytes())
    if (model['detectorSha256']!=sha(WEIGHTS.with_name('detector.json'))
            or model['schema']!='wpt-rally-side-v1' or hz!=30):
        raise ValueError('expected frozen 30 Hz WPT detector and outcome weights')
    geometry = json.loads((Path(__file__).resolve().parents[1]/
                           'source_vision/plai_geometry_experimental.json').read_bytes())
    for row,(first,last,scene) in zip(votes,windows,strict=True):
        # Only positions up to the end of this flight. Motion ratios use the
        # 6 Hz projected image rather than re-reading native, unmasked images.
        lo = max(first,last-77)
        track = rallies.track(scores[lo:last+1])
        mini = np.arange(lo,last+1)//5
        activity = values[mini,::-1]*36
        activity[mini*5<=scene]=0
        feat = rallies.features(remap(track,geometry),activity)
        ball = round(rallies.estimate(feat,model),6) if feat else None
        side,reason = decide(row,ball)
        row.update(side=side, reason=reason, ballNearVote=ball)
    return dict(ballVotes=sum(v['ballNearVote'] is not None for v in votes),
                conflicts=sum(v['reason']=='inconsistent_signals' for v in votes),
                sideModelSha256=sha(model_path))
