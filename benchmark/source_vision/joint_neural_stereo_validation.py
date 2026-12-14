"""Fixed neural64 policy on other historical development windows.
The interval bounds use mark times only; mark coordinates enter grading only.
Not an independent held-out match, no winner labels.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import ROOT,load
from source_clock_track_first import at
from mono_tracks import generate
from joint_neural_stereo import read_windows,annotate,evaluate,assemble_neural
from candidate_funnel_audit import stereo_index,marks_grade
def main():
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    refs={i:v for i,v in refs.items() if int(i) not in (10,20)}
    wins=[]
    for i,r in refs.items():
        ts=[q[0]/50 for q in r['1']]
        wins.append((int(i),min(ts)-.2,max(ts)+.2))
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in wins]
    ra=read_windows(a.rawa,wins);rb=read_windows(a.rawb,wb)
    result=[];totals={k:Counter() for k in ('geometry64','neural64')}
    for i,s,e in wins:
        A,B=ra[i],rb[i];off=at(clock,(s+e)/2)
        aa,bb=generate(A,budget=10),generate(B,budget=10)
        annotate(aa,A);annotate(bb,B)
        variants={}
        for name,weight in [('geometry64',0),('neural64',1)]:
            hs=evaluate(aa,bb,cal,off,64,weight,(A,B));tr,amb=assemble_neural(hs,weight)
            variants[name]=dict(hypotheses=len(hs),pairs=sum(len(h['observations']) for h in tr),ambiguous=amb,oracle=stereo_index(hs),selected=stereo_index(tr))
        ref=refs[str(i)]
        for name,q in variants.items():
            for k in ('oracle','selected'):q[k]=[marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(q[k])]
            for v in q['selected']:totals[name].update(v)
        r=dict(id=i,start=s,end=e,variants=variants)
        result.append(r);print(i,json.dumps(variants),flush=True)
    a.out.write_text(json.dumps(dict(windows=result,totals={k:dict(v) for k,v in totals.items()},scoreEligible=False,limitations=['Historical development marks, not independent evaluation.','Window bounds from mark timestamps; no coordinates in inference.']),indent=2))
    print('TOTAL',json.dumps({k:dict(v) for k,v in totals.items()}),flush=True)
if __name__=='__main__':main()
