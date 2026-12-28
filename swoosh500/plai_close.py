"""Experimental scoring of observed flights on the masked end-view video.

Replay at the time of availability, in seconds since frame zero. A referee
cannot infer a legal double bounce from a single image plane. These hypotheses
are logged for review only, never as official point awards.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .plai_bounce2d import last_bounce
from .plai_reaction import write
from .plai_terminal_vote import load, terminal

FPS = 30
QUIET = 1.85
LAG = 4.6
REARM = 6.


def observations(spots):
    if any(r.get('provenance') != 'source_candidate' or r.get('scoreEligible') is not False
           or type(r['frame']) is not int or r['frame'] < 0 or r['readyFrame'] != r['frame']+12
           or not 0<=r['x']<960 or not 0<=r['y']<540
           or (r['x']<337 and r['y']<153) or (r['x']>=623 and r['y']<83) for r in spots):
        raise ValueError('Expected provisional masked observations with 12-frame delay')
    a = np.asarray([(r['frame']/FPS,r['x'],r['y']) for r in spots],float).reshape(-1,3)
    if np.any(np.diff(a[:,0])<=0):
        raise ValueError('Unordered track')
    return a


def motion(a):
    """Require three plausible consecutive displacements. Ignore rolling balls."""
    dt,dx,dy = np.diff(a, axis=0).T
    vx,vy = dx/(dt*FPS),dy/(dt*FPS)
    v = np.hypot(vx,vy)
    ok = (dt < .101) & (v > np.minimum(10.,.021*(a[1:,2]+55))) & (v < 56)
    aligned = ((vx[1:]*vx[:-1] + vy[1:]*vy[:-1]) > .67*v[1:]*v[:-1])
    good = ok[1:] & ok[:-1] & aligned
    return a[3:][good[1:] & good[:-1]]


def endings(moving):
    """An anchor requires a run of motion followed by quiet, not the end of file."""
    t = moving[:,0]
    for group in np.split(t,1+np.flatnonzero(np.diff(t)>QUIET)):
        if len(group)>=12 and group[-1]-group[0] >= .6:
            yield float(group[-1])


def assess(t, a, moving, bounces, reaction, ready):
    # Use the recent sustained path as a weak vote, especially at the mesh.
    q,n = terminal(t,a)
    p = min(.999,max(.001,reaction))
    margin = .7*math.log(p/(1-p)) + 1.65*q
    contact = last_bounce(bounces,t,ready)
    sign = {'near':-1, 'far':1, None:0}
    evidence = 'motion'
    if contact and contact['bounceSide'] in ('near','far'):
        s = sign[contact['bounceSide']]
        # If play returns to the other half after an impact it is unsafe to
        # interpret that impact as the end. Ignore ambiguous projected heights.
        lo,hi = np.searchsorted(moving[:,0], [contact['t']+.1,t+.75])
        back = moving[lo:hi,2]
        crossed = np.sum(back>184 if s==1 else back<100) >= 4
        if not crossed:
            prior = last_bounce(bounces,contact['t']-.52,ready)
            pair = (prior is not None and prior['bounceSide']==contact['bounceSide']
                    and .18<=contact['t']-prior['t']<=1.2)
            if pair:
                i,j = np.searchsorted(moving[:,0], [prior['t'],contact['t']])
                between = moving[i:j,2]
                pair = not np.any(between>175 if s==1 else between<110)
            margin += (1.85 if pair else .80)*s
            evidence = 'same_half_pair' if pair else 'floor_hint'
    return dict(t=round(t,6), availableAt=round(ready,6),
                side='near' if margin>0 else 'far' if margin<0 else None,
                samples=n, cue=round(q,5), evidence=evidence, margin=round(margin,5),
                scoreEligible=False)


def calls(spots, bounces, dense, frames):
    a = observations(spots)
    if (type(frames) is not int or frames<=0 or (spots and spots[-1]['readyFrame']>=frames)
            or not dense or any(r.get('scoreEligible') is not False
            or not 0 <= r['nearProbability'] <= 1 or not 0 <= r['estimateAt'] <= r['availableAt']
            for r in dense)):
        raise ValueError('Invalid replay input')
    if any(r.get('scoreEligible') is not False or r.get('provenance')!='source_floor_candidate'
           or not 0 <= r['t'] <= r['availableAt'] or r['bounceSide'] not in ('near','far',None)
           for r in bounces):
        raise ValueError('Invalid floor cue')
    grid = np.array([p['estimateAt'] for p in dense])
    delay = np.array([p['availableAt'] for p in dense])-grid
    if (not np.allclose(np.diff(grid),.2,atol=1e-6,rtol=0)
            or not np.allclose(delay,2.94,atol=1e-6,rtol=0)):
        raise ValueError('Unexpected reaction clock')
    moving = motion(a)
    last = -math.inf
    votes = np.array([p['nearProbability'] for p in dense])
    for t in endings(moving):
        # All channels have arrived by t + LAG, including the last negative
        # motion sample at t + QUIET and the final reaction estimate.
        ready = t+LAG
        j = np.searchsorted(grid,t)
        if t-last<REARM or ready>(frames-1)/FPS or j<3 or j+5>=len(grid):
            continue
        if dense[j+5]['availableAt']>ready:
            raise ValueError('Unavailable prediction')
        yield assess(t,a,moving,bounces,float(votes[j-3:j+6].mean()),ready)
        last=t


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['pixels','impacts','responses','output']:
        p.add_argument(name,type=Path)
    p.add_argument('--frames',type=int,required=True)
    args = p.parse_args()
    write(args.output,calls(load(args.pixels),load(args.impacts),load(args.responses),args.frames))
