"""Retrospective, experimental no-ad reconstruction. Never authorizes official points."""
import argparse
import itertools
import json
import math
from pathlib import Path

from ..track_recovery.train import dump,sha


def best_path(probs,games):
    """Max-weight no-ad point sequence ending exactly at a change of ends.

    A completed game needs 4–7 rallies. Every point in a clip must be
    accounted for. Cannot invent, insert, reorder or delete a single point.
    The weights are vote fractions, not calibrated likelihoods.
    """
    if games not in (1,2) or not 4*games<=len(probs)<=7*games:
        return None
    states={(0,0,0):(0.,())}
    for p in probs:
        if type(p) not in (int,float) or not 0<=p<=1:
            return None
        nxt={}
        for (a,b,g),(weight,path) in states.items():
            if g==games:
                continue
            for side in (0,1):
                x,y=a+(side==0),b+(side==1)
                key=(0,0,g+1) if max(x,y)==4 else (x,y,g)
                cost=weight-math.log(max(1e-6,p if side==0 else 1-p))
                proposal=cost,path+(side,)
                if key not in nxt or proposal<nxt[key]:
                    nxt[key]=proposal
        states=nxt
    return states.get((0,0,games),(None,None))[1]


def revise(doc,*,first_game=True):
    if doc['scoreEligible'] is not False or doc['method']!='player-motion':
        raise ValueError('expected experimental motion estimates')
    rows=[dict(r) for r in doc['clips']]
    bounds=[]
    groups=[(k,list(g)) for k,g in itertools.groupby(
        [r for r in rows if not r['skip']],key=lambda r:r['nearTeam'])]
    for i,(team,group) in enumerate(groups):
        expected=1 if first_game and i==0 else 2
        block=dict(first=group[0]['start'],end=group[-1]['end'],count=len(group),nearTeam=team,
                   assumedGames=expected,adjusted=[])
        bounds.append(block)
        if i+1==len(groups) or team is None or groups[i+1][0] is None:
            block['status']='open'
            continue
        # One camera cut can hide multiple points. A repeated formation on
        # either side of a cut leaves continuity unproven.
        if any((r.get('repeatSimilarity') or 0)>.85 for r in group):
            block['status']='ambiguous_restart'
            continue
        if any(r['winner'] is None or r['nearVote'] is None for r in group):
            block['status']='incomplete'
            continue
        path=best_path([r['nearVote'] for r in group],expected)
        if path is None:
            block['status']='invalid_count'
            continue
        changed=[(r,team^side) for r,side in zip(group,path) if team^side!=r['winner']]
        if any(abs(r['nearVote']-.5)>.1 for r,_ in changed):
            block['status']='conflicting_visual_evidence'
            continue
        block['status']='retrospective'
        for row,target in changed:
            row['motionWinner']=row['winner']
            row['winner']=target
            row['agreement']=target==row['ballWinner']
            block['adjusted'].append(row['end'])
    return dict(doc,method='no-ad-reconstruction',assumeFirstGame=first_game,
                clips=rows,changeOfEnds=bounds,offlineOnly=True,productionEligible=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('motion',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--assume-first-game',action='store_true',required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError('keep each revision separate')
    dump(a.out,dict(revise(json.loads(a.motion.read_bytes())),parentSha256=sha(a.motion)))
