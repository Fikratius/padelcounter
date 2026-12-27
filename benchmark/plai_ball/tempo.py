"""Offline, unsupervised grouping of ball flights in a masked recording.

Each continuous shot independently fits two ordered clusters of log movement
and two of log gaps between measured flights. This is adaptation on the input,
not held-out training. A group is a timing proposal, never a verified point.
No scores, winner votes, match duration targets, audio or reference enter it.
"""
import math

import numpy as np

from .joint import power
from .tracks import _support


def _centres(x, minimum):
    """Exact 1-D two-means by sorted split. Ignore tiny or flat clusters."""
    if len(x)<2*minimum:
        return None
    a = np.sort(x)
    sums = np.cumsum(a)
    n = np.arange(minimum, len(a)-minimum+1)
    n = n[a[n-1]<a[n]]
    if not len(n):
        return None
    left = sums[n-1]/n
    right = (sums[-1]-sums[n-1])/(len(a)-n)
    # Maximise between-cluster variation, equivalent to minimising within SSE.
    j = np.argmax(n*(len(a)-n)*(right-left)**2)
    if right[j]-left[j]<.25:
        return None
    return float(left[j]),float(right[j])


def _activity(values):
    # The far court occupies fewer pixels. A single moving team is useful,
    # coordinated movement increases the evidence without being mandatory.
    scale = values/np.array([18.,9.])
    strength = np.log1p(scale.max(axis=1)+.35*scale.min(axis=1))
    model = _centres(strength,6)
    # For short or single-state scenes use the physical motion floors. Keep
    # sub-threshold compression flicker from becoming the high-motion state.
    quiet, playing = model or (0.,math.log(2))
    playing = max(playing,math.log(2))
    evidence = np.clip((strength-quiet)/(playing-quiet),0.,1.)
    return evidence, model is not None


def _join(times, activity, left, right, hz, model):
    """Require sustained motion through an occlusion, not only at its edges."""
    gap = (right-left)/hz
    if gap>4:
        return False
    # Exclude a difference straddling the last measured ball frame.
    i,j = np.searchsorted(times,[left+hz/6,right])
    middle = activity[i:j]
    if len(middle)<3:
        return False
    # Adjacent active samples bound the longest quiet run. A second of rest
    # defeats even a favourable duration estimate.
    active = np.flatnonzero(middle>=.45)
    if not len(active) or np.diff(np.r_[-1,active,len(middle)]).max()>6:
        return False
    short, long = model or (math.log(.6),math.log(4))
    relative = np.clip((math.log(gap)-short)/(long-short),0.,1.)
    return bool(middle.mean() >= .35+.35*relative)


def _scene(observed, values, times, hz):
    ticks = np.flatnonzero(observed)
    info = dict(supportedFrames=len(ticks),activityFits=0,gapFits=0,
                bridgedGaps=0,rejectedNoise=0,truncatedBouts=0)
    if not len(ticks):
        return [],info
    activity, fitted = _activity(values)
    info['activityFits'] = int(fitted)
    gaps = np.diff(ticks)/hz
    # Exclude native frame jitter and very long breaks from the gap fit.
    model = _centres(np.log(gaps[(gaps>=.25)&(gaps<=12)]),3)
    info['gapFits'] = int(model is not None)
    boundaries = []
    for k in np.flatnonzero(gaps>1):
        if _join(times,activity,ticks[k],ticks[k+1],hz,model):
            info['bridgedGaps'] += 1
        else:
            boundaries.append(k+1)
    windows = []
    for group in np.split(ticks,boundaries):
        first,last = int(group[0]),int(group[-1])
        span = last-first+1
        lo,hi = np.searchsorted(times,[first,last+1])
        moving = activity[lo:hi]
        if (span<hz or len(group)<max(8,round(.35*hz)) or
                np.count_nonzero(moving>=.45)<2 or moving.sum()<1.5):
            info['rejectedNoise'] += 1
        elif len(observed)-last-1<math.ceil(hz):
            info['truncatedBouts'] += 1
        else:
            windows.append((first,last))
    return windows,info


def segment(scores, mini, cuts, hz):
    """Return native (first,last,scene) windows, aggregate diagnostics, 6 Hz power."""
    if (not 15<=hz<=60 or scores.ndim!=3 or scores.shape[1:]!=(12,3)
            or not np.isfinite(scores).all() or mini.shape[1:]!=(90,160,3)
            or mini.dtype!=np.uint8 or abs(len(mini)-len(scores)*6/hz)>1):
        raise ValueError('expected synchronised masked video and native detections')
    cuts = list(cuts)
    if any(not isinstance(c,(int,np.integer)) or not 0<=c<len(scores) for c in cuts):
        raise ValueError('invalid source cut')
    edges = sorted({0,len(scores),*map(int,cuts)})
    times = np.floor(np.arange(len(mini))*hz/6).astype(np.int64)
    values = power(mini)
    windows = []
    stats = dict(openTail=False,bridgedGaps=0,activityFits=0,gapFits=0,
                 truncatedBouts=0,supportedFrames=0,rejectedNoise=0)
    for lo,hi in zip(edges,edges[1:]):
        a,b = np.searchsorted(times,[lo,hi])
        if a==b:
            continue
        values[a] = 0  # Never count a difference spanning a camera cut.
        observed,_,_ = _support(scores[lo:hi],hz)
        local,info = _scene(observed,values[a:b],times[a:b]-lo,hz)
        windows.extend((lo+first,lo+last,lo) for first,last in local)
        for key,total in info.items():
            stats[key] += total
        if hi==len(scores):
            stats['openTail'] = bool(info['truncatedBouts'])
    return windows,stats,values
