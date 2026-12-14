"""Offline recovery over a nominated serve-to-terminal evaluation clip.
No human outcome or contact coordinates in candidate generation."""
import argparse,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load
from source_clock_track_first import at
from joint_neural_lag_ab import read,inverse
from direct_pair_beam import candidates,beam
from terminal_ray_recovery import records

def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    s,e=a.start,a.end
    A=read(a.rawa,[(1,s-.2,e+.2)])[1]
    B=read(a.rawb,[(1,s+at(clock,s)-.2,e+at(clock,e)+.2)])[1]
    old={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        if r['t']>e:break
        if r['t']>=s:
            p=(r['modes']['rate-aware'].get('source') or {}).get('p')
            if p:old[r['frame']]=p
    rows=candidates(A,B,cal,clock)
    variants={}
    # Fit independently in overlapping 1.6s windows, publish only core.
    for width in (24,48):
        sel={};fragments=[]
        for lo in np.arange(s,e,1.2):
            hi=min(e,lo+1.2)
            rr=[(t,p) for t,p in rows if lo-.2<=t<hi+.2]
            chosen,paths=beam(rr,width=width)
            for k,p in chosen.items():
                if lo-1e-8<=k/50<hi-1e-8:sel[k]=dict(p,readyAt=hi+.35,identityCertified=False,calibrationCertified=False)
            fragments.extend([dict(start=p[0]['frame']/50,end=p[-1]['frame']/50,n=len(p)) for p in paths])
        common=[p for k,p in sel.items() if k in old]
        summary=dict(selected=len(sel),newOnly=sum(k not in old for k in sel),common=len(common),commonWithin25cm=sum(math.dist(p['xyz'],old[p['frame']]['xyz'])<=.25 for p in common),perSecond=dict(Counter(int(k/50) for k in sel)),fragments=fragments)
        variants[str(width)]=dict(summary,paths=list(sel.values()))
        print(width,json.dumps({k:v for k,v in summary.items() if k!='fragments'}),flush=True)
    a.out.write_text(json.dumps(dict(start=s,end=e,old=len(old),candidateFrames=len(rows),candidatePairs=sum(len(x) for t,x in rows),variants=variants,scoreEligible=False),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    p.add_argument('--start',type=float,required=True);p.add_argument('--end',type=float,required=True)
    run(p.parse_args())
