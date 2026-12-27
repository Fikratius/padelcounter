"""Experimental court-side estimates using one second of post-stop video.

An incoming flight followed by a local, decaying response is consistent with
an unsuccessful return. It cannot establish a legal bounce, contact or fault.
Only the existing masked detections and projected YUV miniatures are used.
"""
from bisect import bisect_right
import json
import math
from pathlib import Path

import numpy as np

from benchmark.plai_blind.replay import projection
from .joint import remap
from .tracks import _select, _support


def _flight(rows, hz):
    """Trace backwards from observed endpoints. No extrapolated final point."""
    selected, keep, _ = _select(rows, hz)
    points = [a[b].tolist() for a, b in zip(selected, keep)]
    paths = []
    for end in points[-1]:
        for gap in (1, 2, 3):
            for before in points[-1-gap]:
                path = [(0,end), (gap,before)]
                vx, vy = ((before[k]-end[k])/gap for k in (1,2))
                if not 2.5 <= math.hypot(vx,vy)*hz/30 <= 90:
                    continue
                for t in range(gap+1, len(points)):
                    time, (_,x,y) = path[-1]
                    dt = t-time
                    if dt>3:
                        break
                    options = []
                    for p in points[-1-t]:
                        dx, dy = (p[1]-x)/dt, (p[2]-y)/dt
                        if not 2.5 <= math.hypot(dx,dy)*hz/30 <= 90:
                            continue
                        if (dx*vx+dy*vy > 0 and
                                math.hypot(dx-vx,dy-vy) <= 3.5+.14*math.hypot(dx,dy)):
                            options.append((p,dx,dy))
                    if len(options)>1:
                        break
                    if options:
                        p,vx,vy = options[0]
                        path.append((t,p))
                span = path[-1][0]
                strong = sum(p[0]>=0 for _,p in path)
                if (len(path)>=5 and strong>=2 and span>=.1*hz and 2*len(path)>span
                        and math.dist(path[0][1][1:],path[-1][1][1:])>=28):
                    paths.append((len(path)+.5*strong, path))
    if not paths:
        return None
    best, path = max(paths,key=lambda q:q[0])
    # Two comparably supported flights converging from different locations or
    # ending at different pixels cannot identify a unique terminal trajectory.
    for quality, other in paths:
        if quality < best-1:
            continue
        if math.dist(path[0][1][1:],other[0][1][1:])>30:
            return None
        shared = {t:p for t,p in path}
        if any(math.dist(p[1:],shared[t][1:])>30 for t,p in other if t in shared):
            return None
    return np.array([p for t,p in path])


def _response(clip, path, geometry, masks):
    # Coordinates are provisional. An elevated near-side ball can project into
    # the far half. A high image position alone is never a winner cue.
    x,y = remap(path[:1,1:]/2,geometry)[0]/6
    if abs(y-43)<4 or not 21<y<77 or abs(x-80)>=21+.43*y:
        return None, 'unclear_depth'
    near = y>43
    target, other = masks if near else masks[::-1]
    yy,xx = np.ogrid[:90,:160]
    local = target & (abs(xx-x)<=10) & (abs(yy-y)<=13)
    moved = np.abs(np.diff(clip[:,:,:,0].astype(np.int16),axis=0))>22
    # A moving isolated highlight is insufficient. Require neighbouring motion.
    paired = moved[:,:,1:] & moved[:,:,:-1]
    moved = np.pad(paired,((0,0),(0,0),(1,0)))
    if np.any(moved[:,target|other].mean(axis=1)>.35):
        return None, 'unstable_view'
    local_motion = moved[:,local].sum(axis=1)
    early, late = np.median(local_motion[:3]), np.median(local_motion[3:])
    if early < (10 if near else 6) or late > .6*early:
        return None, 'no_local_settling'
    # Persistent bilateral play suggests an occlusion rather than a stop.
    ongoing = ((moved[:,target].sum(axis=1)>=(18 if near else 9)) &
               (moved[:,other].sum(axis=1)>=(9 if near else 18)))
    if ongoing[3:].sum()>=2:
        return None, 'ongoing_motion'
    advance = (path[0,2]-path[-1,2])*(1 if near else -1)
    if advance < -15:
        return None, 'outgoing_flight'
    return ('far' if near else 'near'), ('approach' if advance>=20 else 'lateral')


def _decision(row, path, motion):
    candidate, evidence = motion
    if candidate is None:
        return None, evidence
    votes = [v for v in (row.get('nearVote'),row.get('ballNearVote')) if v is not None]
    margins = [(v-.5)*(1 if candidate=='near' else -1) for v in votes]
    if any(m <= -.08 for m in margins) or row['side'] not in (None,candidate):
        return None, 'inconsistent_signals'
    # Lateral paths have little depth evidence. Require agreement of both
    # frozen classifiers. A weak vote needs a longer, directed measured flight.
    if evidence=='lateral':
        if len(margins)==2 and min(margins)>=.08:
            return candidate, None
    elif row['side']==candidate or (len(path)>=6 and (path[:,0]>=0).sum()>=3
                                  and max(margins,default=0)>=.02):
        return candidate, None
    return None, 'weak_vote'


def decide(windows,votes,scores,mini,cuts,hz):
    """Return new side votes before team assignment. Never propagate a prior winner."""
    if not 15<=hz<=60 or scores.shape[1:]!=(12,3) or mini.shape[1:]!=(90,160,3):
        raise ValueError('expected native detector and projected video inputs')
    geometry = json.loads((Path(__file__).resolve().parents[1]/
                           'source_vision/plai_geometry_experimental.json').read_bytes())
    sy,sx = projection()
    y,x = np.indices((90,160))
    court = (abs(x-80)<23+.43*y) & (y>=19) & (y<78) & ((sx>=56)|(sy>=26))
    masks = (court & (y>=43),court & (y<43))
    ends = sorted({0,len(scores),*cuts})
    result = []
    for i,((start,last,scene),row) in enumerate(zip(windows,votes,strict=True)):
        if not 0<=scene<=start<=last<len(scores):
            raise ValueError('invalid flight interval')
        side, reason = None, row['reason']
        cut = bisect_right(ends,last)
        stop = last+math.ceil(hz)+1
        m = math.floor(last*6/hz)
        if reason not in (None,'weak_vote'):
            pass
        elif (scene!=ends[cut-1] or stop>ends[cut] or m+7>len(mini)
              or (i+1<len(windows) and windows[i+1][0]<stop)):
            reason = 'incomplete_response'
        elif _support(scores[last+1:stop],hz)[0].any():
            reason = 'renewed_flight'
        else:
            lo = max(start,last-math.ceil(.5*hz))
            path = _flight(scores[lo:last+1],hz) if last-lo>=4 else None
            if path is None:
                reason = 'uncertain_flight'
            else:
                side, reason = _decision(row,path,_response(mini[m:m+7],path,geometry,masks))
        result.append(dict(row,side=side,reason=reason))
    return result
