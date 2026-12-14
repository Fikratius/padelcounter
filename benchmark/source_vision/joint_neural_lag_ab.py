"""Bounded-window source track association, offline diagnostic only.
Input capture clocks and candidate-ready clocks remain distinct.
Never use reference coordinates in proposal generation or selection.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from collections import Counter
from stereo import ROOT,load
from terminal_ray_recovery import records
from source_clock_track_first import at
from mono_tracks import generate
from joint_neural_stereo import bank,annotate,evaluate,assemble_neural
from candidate_funnel_audit import stereo_index,marks_grade

def inverse(t,c):
    return (t-c['offset']+c['drift']*c['center'])/(1+c['drift'])
def read(p,wins):
    out={i:[] for i,s,e in wins};end=max(e for i,s,e in wins)
    for r in records(p):
        if r['t']>end:break
        for i,s,e in wins:
            if s<=r['t']<=e:
                b=bank(r);b['readyAt']=max(r['t'],r['readyAt']);out[i].append(b)
    return out
def window_paths(A,B,cal,clock,start,end,span,core=.16):
    out=[];counts=Counter()
    for lo in np.arange(start,end,core):
        hi=min(end,lo+core);s=lo-(span-core)/2;e=lo+(span+core)/2
        a=[r for r in A if s<=r['t']<=e]
        b=[r for r in B if s<=inverse(r['t'],clock)<=e]
        if len(a)<6 or len(b)<6:continue
        aa,bb=generate(a,budget=10),generate(b,budget=10)
        annotate(aa,a);annotate(bb,b)
        off=at(clock,(s+e)/2)
        hs=evaluate(aa,bb,cal,off,64,1,(a,b));tr,amb=assemble_neural(hs,1)
        ready=max([r['readyAt'] for r in a]+[inverse(r['readyAt'],clock) for r in b])
        # These are capture-clock model availability bounds, not wall-clock
        # computation latency. The approximate clock is not certified.
        for h in tr:
            for o in h['observations']:
                t=o['t']
                if lo-1e-8<=t<hi-1e-8:
                    p=dict(o['source'],readyAt=max(t,ready),identityCertified=False,calibrationCertified=False)
                    out.append(dict(o,source=p))
        counts['windows']+=1;counts['ambiguous']+=amb
    assert len({o['frame'] for o in out})==len(out)
    return out,dict(counts)
def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    wins=[(10,156.4,158.0),(20,355.8,357.5),(17,304.0,305.6)]
    aw=[(i,s-.4,e+.4) for i,s,e in wins];bw=[(i,s+at(clock,s)-.4,e+at(clock,e)+.4) for i,s,e in wins]
    ra=read(a.rawa,aw);rb=read(a.rawb,bw)
    result=[]
    for i,s,e in wins:
        ref=load(ROOT/'real13/anchors.json')[str(i)]
        variants={}
        for span in (.40,.64,.96):
            rows,c=window_paths(ra[i],rb[i],cal,clock,s,e,span)
            delays=[o['source']['readyAt']-o['t'] for o in rows]
            marks=[marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(stereo_index([dict(observations=rows)]))]
            variants[str(span)]=dict(counts=c,pairs=len(rows),marks=marks,maxDelay=max(delays,default=None),medianDelay=float(np.median(delays)) if delays else None,over500ms=sum(v>.5 for v in delays),paths=[o['source'] for o in rows])
            print(i,span, json.dumps({k:v for k,v in variants[str(span)].items() if k!='paths'}),flush=True)
        result.append(dict(id=i,start=s,end=e,variants=variants))
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Archived detector readiness, not measured compute latency.','Historical development intervals.','Approximate source clock.','No score labels used in search.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
