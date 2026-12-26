"""2-D ball flight proposals from masked WPT logits, never point decisions."""
from collections import deque
import math

import numpy as np


def _select(scores, hz):
    logit, x, y = scores.transpose(2, 0, 1)
    # 1920x1080 coordinates, provisional PLAI search trapezoid and overlay margin.
    valid = ((logit >= -1.7) & (abs(x-920) < 370+.56*y) & (y>5) & (y<1060)
             & (x>6) & (x<1914) & ((x>675) | (y>306)))
    # Discard locations occupied in half a second's worth of frames within
    # each second. Count distinct frames, so nearby duplicate peaks do not vote.
    frame, slot = np.nonzero(valid)
    cell = (y[frame,slot]//12).astype(int)*160 + (x[frame,slot]//12).astype(int)
    key = np.floor(frame/hz).astype(int)*14400 + cell
    _, idx = np.unique(frame*14400+cell, return_index=True)
    _, inverse = np.unique(key,return_inverse=True)
    inverse = inverse.ravel()
    fixed = np.bincount(inverse[idx])[inverse] >= hz/2
    valid[frame[fixed],slot[fixed]] = False
    rank = np.argsort(-np.where(valid,logit,-np.inf),axis=1)[:,:5]
    keep = np.take_along_axis(valid,rank,axis=1)
    selected = np.take_along_axis(scores,rank[:,:,None],axis=1)
    return selected,keep,int(fixed.sum())


def _support(scores,hz):
    """Keep competing endpoint tracks and new seeds at each instant.

    Abrupt turns can start a new segment at any measured point. Only
    consecutive smooth segments contribute, with no invented detections.
    """
    selected, keep, fixed = _select(scores,hz)
    observed = np.zeros(len(scores),bool)
    history = deque(maxlen=3)
    for t,(points,ok) in enumerate(zip(selected,keep)):
        beam = []
        for logit,x,y in points[ok].tolist():
            strong = int(logit >= 0)
            best = seed = None
            best_rank = seed_rank = -math.inf
            for gap,previous in enumerate(reversed(history),1):
                for px,py,tracks in previous:
                    dx,dy = (x-px)/gap,(y-py)/gap
                    speed = math.hypot(dx,dy)
                    if not 2.5 <= speed*hz/30 <= 90:
                        continue
                    # Every pair is allowed to seed a fresh flight after contact.
                    rank = min(speed,12)/12 - .7*(gap-1)
                    if rank > seed_rank:
                        seed_rank = rank
                        seed = (dx,dy, (t-gap,t), tracks[0]+strong, speed*gap, 0.)
                    for vx,vy,times,accepted,length,err in tracks[1:]:
                        residual = math.hypot(dx-vx,dy-vy)
                        gate = 3.5 + .14*speed + 1.*(gap-1)
                        if residual > gate or dx*vx+dy*vy <= 0:
                            continue
                        error = .8*err + residual/gate
                        quality = min(len(times),10)+.3*min(accepted,5)-error-.35*(gap-1)
                        if quality > best_rank:
                            best_rank = quality
                            best = (dx,dy,(*times[-9:],t),accepted+strong,
                                    length+speed*gap,error)
            tracks = [strong]
            if seed:
                tracks.append(seed)
            if best:
                tracks.append(best)
                _,_,times,accepted,length,_ = best
                if (len(times)>=5 and (accepted>=2 or len(times)>=6)
                        and length>=24 and len(times)*2 >= t-times[0]+1):
                    observed[list(times)] = True
            beam.append((x,y,tracks))
        history.append(beam)
    return observed, int(keep.any(axis=1).sum()), fixed


def segment(scores,cuts,hz):
    """Return (start, last measured frame, scene start) and anonymous counts.

    A stop means no supported flight for at least one second. Occlusion and
    detector misses can also cause a stop. No label, audio or score is read.
    """
    a = np.asarray(scores)
    if (a.ndim!=3 or a.shape[1:]!=(12,3) or not np.isfinite(a).all()
            or not 15<=hz<=60):
        raise ValueError('expected finite [N,12,3] detections at 15 to 60 Hz')
    hz = float(hz)
    cuts = list(cuts)
    if any(not isinstance(i,(int,np.integer)) or not 0<=i<len(a) for i in cuts):
        raise ValueError('expected scene starts in source frames')
    edges = sorted({0,len(a),*map(int,cuts)})
    windows = []
    stats = dict(openTail=False,candidateFrames=0, supportedFrames=0, staticPeaks=0,
                 shortBouts=0, truncatedBouts=0)
    for lo,hi in zip(edges,edges[1:]):
        observed,candidates,fixed = _support(a[lo:hi],hz)
        positions = np.flatnonzero(observed)
        stats['candidateFrames'] += candidates
        stats['supportedFrames'] += len(positions)
        stats['staticPeaks'] += fixed
        if not len(positions):
            continue
        for group in np.split(positions,np.flatnonzero(np.diff(positions)>hz)+1):
            first,last = int(group[0])+lo,int(group[-1])+lo
            if hi-last-1 < math.ceil(hz):
                stats['openTail'] |= hi==len(a)
                stats['truncatedBouts'] += 1
                continue
            if len(group)<max(8,round(.35*hz)) or last-first+1<hz:
                stats['shortBouts'] += 1
                continue
            windows.append((first,last,lo))
    return windows,stats
