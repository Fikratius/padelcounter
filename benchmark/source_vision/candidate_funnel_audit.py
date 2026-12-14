"""Offline localization of missing candidates before stereo selection.
Historical marks enter grading only. No known score used in search.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from stereo import ROOT,load
from terminal_candidate_refusion import load_windows,grade
from source_clock_track_first import at,evaluate
from mono_tracks import generate
from mono_stereo import assemble
def mono_index(tracks):
    d=defaultdict(list)
    for t in tracks:
        for p in t['observations']:d[p['frame']].append(p['uv'])
    return d
def stereo_index(tracks):
    d=[defaultdict(list),defaultdict(list)]
    for h in tracks:
        for p in h['observations']:
            q=p['source'];d[0][q['frame']].append(q['a']);d[1][q['gopro_frame']].append(q['b'])
    return d
def marks_grade(marks,idx):
    c=Counter(correct=0,wrong=0,missing=0)
    for fr,x,y in marks:
        ps=idx.get(fr,[])
        c['missing' if not ps else 'correct' if min(math.dist((x,y),p[:2]) for p in ps)<=15 else 'wrong']+=1
    return dict(c)
def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    clock=load(a.archive/'source-manifest.json')['clock']
    wins=[(10,156.4,158.0),(20,355.8,357.5)]
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in wins]
    ra=load_windows(a.rawa,wins,True);rb=load_windows(a.rawb,wb,True)
    result=[]
    for i,s,e in wins:
        A,B=ra[i],rb[i];d=at(clock,(s+e)/2)
        ref=load(ROOT/'real13/anchors.json')[str(i)]
        aa,bb=generate(A,budget=10),generate(B,budget=10)
        _,hs=evaluate(aa,bb,cal,d,cap=64);tr,amb=assemble(hs)
        stages={'monoOracle':[mono_index(aa),mono_index(bb)],'stereoOracle':stereo_index(hs),'selectedStereo':stereo_index(tr)}
        scores={k:[marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(v)] for k,v in stages.items()}
        # An alternative search with expanded proposal cap, same gates and no
        # modification of neural scores or target coordinates.
        _,wide=evaluate(aa,bb,cal,d,cap=256)
        wt,wa=assemble(wide)
        scores['wideStereoOracle']=[marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(stereo_index(wide))]
        scores['wideSelectedStereo']=[marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(stereo_index(wt))]
        r=dict(id=i,tracklets=[len(aa),len(bb)],hypotheses=[len(hs),len(wide)],scores=scores,confirmed=False)
        result.append(r);print(json.dumps(r),flush=True)
    a.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
