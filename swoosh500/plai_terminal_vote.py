"""Experimental single-camera terminal-half votes, outside the net judge.

Use masked pixel tracks and the timing and player-reaction hypotheses. Court
geometry is approximate, in 960x540 pixels. A high ball or glass rebound can
invalidate the apparent half. This is deliberately never score eligible.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from .plai_reaction import write


def terminal(t, tracks):
    # The location of the last sustained flight is more useful than an
    # isolated measurement. Close to the net, retain the approach direction.
    rows = tracks[np.searchsorted(tracks[:,0], t-1.5):np.searchsorted(tracks[:,0], t+.8)]
    if len(rows) < 4:
        return 0.,0
    dt, dx, dy = np.diff(rows, axis=0).T
    speed = np.hypot(dx,dy) / (dt*30)
    ok = (dt < .105) & (speed >= 1.) & (speed < 54)
    # Require a pair of consecutive, directionally consistent steps.
    valid = ok[1:] & ok[:-1] & (dx[1:]*dx[:-1]+dy[1:]*dy[:-1] > 0)
    if valid.sum() < 3:
        return 0.,0
    contact = rows[2:][valid]
    # Far-side loss votes near. Near-side loss votes far. Do not guess a
    # bounce across the net band. Prior action breaks ties at the mesh.
    y = contact[:,2]
    vote = np.clip((137-y)/38,-1.,1.)
    vote[(y>117)&(y<158)] = 0
    w = np.exp((contact[:,0]-t)/.55)
    q = float(vote @ w / w.sum())
    return q, len(y)


def combine(reactions, flights, pixels):
    # Local arbitration only. No entry can retroactively alter a decision.
    # The earliest possible release includes the complete lookahead.
    tracks = np.asarray([(a['frame']/30,a['x'],a['y']) for a in pixels
                         if a['provenance']=='source_candidate' and a['scoreEligible'] is False
                         and a['readyFrame']==a['frame']+12], dtype=float).reshape(-1,3)
    if not np.isfinite(tracks).all() or (np.diff(tracks[:,0])<=0).any():
        raise ValueError('Invalid track clock')
    last = -math.inf
    # Anchors are natural candidates from either channel. Each input carries
    # its own publication clock. No inaccessible candidate can veto another.
    for item in sorted([*reactions,*flights],key=lambda e:(e['availableAt'], e['t'])):
        if (item.get('scoreEligible') is not False or item['availableAt'] < item['t']+1.2
                or not 0 <= item['nearProbability'] <= 1):
            raise ValueError('Unexpected candidate')
        t = item['t']
        if t-last < 6:
            continue
        q,n = terminal(t,tracks)
        if 'sourceLastFlight' not in item and n < 3:
            continue
        # Bound the geometric cue. Its magnitude is a heuristic margin,
        # not a calibrated probability of a correct ruling.
        p = np.clip(item['nearProbability'], .001,.999)
        margin = math.log(p/(1-p)) + 1.65*q
        winner = None if margin==0 else ('near' if margin>0 else 'far')
        last = t
        yield dict(t=t,availableAt=item['availableAt'],side=winner,
                   cue=round(q,6), samples=n, margin=round(margin,6), scoreEligible=False)


def load(path):
    return list(map(json.loads,path.read_text().splitlines()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['reaction','flights','pixels','output']:
        p.add_argument(name,type=Path)
    a = p.parse_args()
    write(a.output, combine(load(a.reaction),load(a.flights),load(a.pixels)))
