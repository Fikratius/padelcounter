"""Local geometric review of end-view calls, with no extra lookahead.

This module depends on the red court's approximate image geometry.
The projected edge is not proof of contact. An airborne ball may project
beyond the floor. Every proposed decision remains provisional.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .plai_close import observations
from .plai_reaction import write
from .plai_terminal_vote import load


def window(a, start, stop):
    i,j = np.searchsorted(a[:,0], [start, stop])
    return a[i:j]


def mesh(t, a):
    """Ball approaches the tape, then stays near the mesh instead of crossing."""
    for stamp,x,y in window(a,t-.45,t+.25):
        if abs(x-477)>172 or not 124<=y<=155:
            continue
        tail = window(a,stamp+.05,stamp+.62)
        nearby = tail[(np.abs(tail[:,1]-x)<45)&(tail[:,2]>=116)&(tail[:,2]<=161)]
        if len(nearby)<7 or nearby[-1,0]-nearby[0,0]<.26:
            continue
        previous = window(a,stamp-.45,stamp-.06)
        prior = previous[np.abs(previous[:,1]-x)<110]
        if len(prior)<5:
            continue
        depths = prior[:,2]
        if np.sum(depths<107)>=4 and np.max(depths)<160:
            return 1
        if np.sum(depths>170)>=4 and np.min(depths)>115:
            return -1
    return 0


def flank(t, a, contacts):
    """Infer a possible direct near-side fence hit, with a prior-bounce veto."""
    path = window(a,t-2.65,t+.15)
    if len(path)<5:
        return
    # Correct for slight camera roll at either side. Require persistent
    # movement towards the edge, not a lone highlight or the net post.
    x,y = path[:,1:].T
    excess = abs(x-476)-(.91*(y+.012*(x-477))+31)
    for k in np.flatnonzero((excess>19)&(y>=150)&(y<370)):
        stamp = path[k,0]
        same = (x-x[k])**2+(y-y[k])**2 < 120**2
        support = path[(abs(path[:,0]-stamp)<.16)&same&(excess>8)]
        if len(support)<3:
            continue
        dt = support[-1,0]-support[0,0]
        vy = (support[-1,2]-support[0,2])/dt
        if abs(vy)<115:
            continue
        if any(stamp-.85 <= b['t'] <= stamp+.06 and b['y']>163 for b in contacts):
            continue
        before = window(a,stamp-1.,stamp-.1)
        if vy>0 and np.sum(before[:,2]<112)>=3:
            # A later controlled return to the tape casts doubt on the
            # supposed wall impact. Do not overrule that last exchange.
            later = window(a,stamp+.55,t+.45)
            if np.sum((later[:,2]>125)&(later[:,2]<165))<4:
                return float(stamp),1
        if vy<0 and np.sum(before[:,2]>225)>=3:
            return float(stamp),-1


def second(t, points, contacts):
    # A loose return after a double bounce can look like another shot.
    # Require compatible motion and two successive low contacts without
    # evidence of crossing the net or a reversal due to a racket.
    for p,q in zip(contacts, contacts[1:]):
        if not (p['bounceSide'] and p['bounceSide']==q['bounceSide']
                and .3<=q['t']-p['t']<=1.2 and .6<t-q['t']<2.65):
            continue
        v,w = np.asarray(p['postVelocity']),np.asarray(q['preVelocity'])
        dt = (q['t']-p['t'])*30
        xy = np.array([q['x']-p['x'],q['y']-p['y']])
        if np.linalg.norm(.5*dt*(v+w)-xy)>max(24.,.5*np.linalg.norm(xy)):
            continue
        run = window(points,p['t'],q['t'])
        if len(run)<.7*dt or q['impulse']>p['impulse']*1.15:
            continue
        if p['bounceSide']=='near' and np.min(run[:,2])>124:
            return q['t'],-1
        if p['bounceSide']=='far' and np.max(run[:,2])<150:
            return q['t'],1


def review(item, points, bounces):
    t,ready = item['t'],item['availableAt']
    if (item.get('scoreEligible') is not False or not 0<=t<=ready-1.6
            or not math.isfinite(ready) or not math.isfinite(item['margin'])):
        raise ValueError('Expected delayed experimental call')
    contacts = [b for b in bounces if b['availableAt']<=ready and t-4<b['t']<t+1]
    edge = flank(t,points,contacts)
    mesh_side = mesh(t,points)
    double = second(t,points,contacts)
    margin, evidence = item['margin'], item['evidence']
    # The last physical cue can precede collection of a dead ball.
    # Never make its availability earlier than the original proposal.
    if mesh_side and not edge:
        margin = mesh_side*1.5 + .3*margin
        evidence = 'mesh_stall'
    elif edge:
        impact,side = edge
        margin = side*2 + .35*margin
        t = min(t,impact)
        evidence = 'possible_direct_fence'
    elif double:
        t,side = double
        margin = side*2 + .25*margin
        evidence = 'possible_second_bounce'
    elif (evidence=='same_half_pair' and item['cue']*margin<0
          and abs(item['cue'])>.5):
        # A previous pair of low contacts on the other half does not
        # outweigh a subsequent crossing followed by a new floor impulse.
        land = [b for b in contacts if t+.25<=b['t']<=t+.92 and b['bounceSide']]
        if land and ((land[0]['bounceSide']=='far')==(item['cue']>0)):
            margin = 2*item['cue']
            evidence = 'later_landing'
    return dict(item,t=round(float(t),6),evidence=evidence,margin=round(margin,5),
                side='near' if margin>0 else 'far' if margin<0 else None)


def revise(events, pixels, bounces):
    a = observations(pixels)
    if any(not math.isfinite(b['t']) or not math.isfinite(b['availableAt']) for b in bounces):
        raise ValueError('Non-finite impact clock')
    if any(b.get('scoreEligible') is not False or b.get('provenance')!='source_floor_candidate'
           or not 0<=b['t']<=b['availableAt'] for b in bounces):
        raise ValueError('Unexpected impact record')
    last = release = -math.inf
    for item in events:
        proposal = review(item,a,bounces)
        if proposal['t']<=last or proposal['availableAt']<=release:
            raise ValueError('Non-monotone proposal stream')
        yield proposal
        last,release = proposal['t'],proposal['availableAt']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('calls','track','bounces','out'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    write(args.out,revise(load(args.calls),load(args.track),load(args.bounces)))
