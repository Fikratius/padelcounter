"""Re-search original raw scored candidates in disputed follow-up windows.
Retain only beam-selected actual pixel pairs. No manual outcome in search.
"""
import argparse,json
from pathlib import Path
import numpy as np
from stereo import load
from source_clock_track_first import at
from joint_neural_lag_ab import read
from direct_pair_beam import candidates,beam
from terminal_ray_recovery import records
def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    wins=[(43,2625.32,2627.4),(61,3671.90,3673.8)]
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in wins]
    A=read(a.rawa,wins);B=read(a.rawb,wb)
    result=[]
    for i,s,e in wins:
        rows=candidates(A[i],B[i],cal,clock)
        sel,fr=beam(rows)
        variants=[]
        for path in fr:
            q=dict(start=path[0]['frame']/50,end=path[-1]['frame']/50,count=len(path),minXYZ=np.min([p['xyz'] for p in path],axis=0).tolist(),maxXYZ=np.max([p['xyz'] for p in path],axis=0).tolist(),medianCue=float(np.median([p['neuralCue'] for p in path])),paths=path)
            variants.append(q)
        r=dict(id=i,start=s,end=e,frames=len(rows),candidatePairs=sum(len(x) for t,x in rows),selected=len(sel),fragments=variants)
        result.append(r)
        print(json.dumps({**r,'fragments':[{k:v for k,v in q.items() if k!='paths'} for q in variants]}),flush=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Targeted offline search, uncertain identity/calibration.','No independent surface or scoring certificate.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
