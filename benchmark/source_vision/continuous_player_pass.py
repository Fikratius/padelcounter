"""Reassociate measured player archive, preserving partial observations.
No manual identities or expected match score enter assignment."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
from player_tracklets import PlayerTracklets
from player_fusion import fuse
def consensus(a,b):
    if a['frame']!=b['frame'] or len(a['players'])!=len(b['players']):raise ValueError('incompatible identity samples')
    ps=[]
    for x,y in zip(a['players'],b['players']):
        if x['xy']!=y['xy'] or x['trackletId']!=y['trackletId']:raise ValueError('incompatible measured player')
        q=dict(x)
        if x['persistentId'] is None or x['persistentId']!=y['persistentId']:q.update(persistentId=None,conditionalTeam=None)
        ps.append(q)
    return dict(a,players=ps,associationMode='conditional_agreement')

def export_consensus(root):
    counts=Counter()
    with gzip.open(root/'fixed.jsonl.gz','rt') as fa,gzip.open(root/'bank.jsonl.gz','rt') as fb,gzip.open(root/'consensus.jsonl.gz','wt') as out:
        for a,b in zip(map(json.loads,fa),map(json.loads,fb),strict=True):
            r=consensus(a,b);ps=r['players'];n=sum(q['persistentId'] is not None for q in ps)
            counts['samples']+=1;counts['detections']+=len(ps);counts['assigned']+=n;counts['partial']+=0<n<4;counts['full']+=n==4
            counts['mixed']+=any(len({q['conditionalTeam'] for q in ps if q['side']==s and q['conditionalTeam'] is not None})>1 for s in [-1,1])
            out.write(json.dumps(r,allow_nan=False)+'\n')
    (root/'consensus.json').write_text(json.dumps(dict(counts),indent=2));return dict(counts)

def run(a):
    rows=[];tracker=PlayerTracklets(max_gap=1.5)
    with gzip.open(a.input,'rt') as f:
        for r in map(json.loads,f):
            ps=[p for p in r['players'] if len(p.get('appearance',[]))==72]
            rows.append(dict(r,players=tracker.step(r['t'],ps)))
    a.out.mkdir(parents=True,exist_ok=True)
    for name,bank in [('fixed',False),('bank',True)]:
        linked,rep=fuse(rows,anchor_bank=bank)
        rep['localTracklets']=tracker.report()
        rep['partialRosterSamples']=sum(0<sum(p['persistentId'] is not None for p in r['players'])<4 for r in linked)
        rep['mixedTeamSamples']=sum(any(len({p['conditionalTeam'] for p in r['players'] if p['side']==s and p['conditionalTeam'] is not None})>1 for s in (-1,1)) for r in linked)
        with gzip.open(a.out/(name+'.jsonl.gz'),'wt') as f:
            for r in linked:f.write(json.dumps(r,allow_nan=False)+'\n')
        (a.out/(name+'.json')).write_text(json.dumps(rep,indent=2))
        print(name,json.dumps(rep),flush=True)
    print('consensus',json.dumps(export_consensus(a.out)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);run(p.parse_args())
