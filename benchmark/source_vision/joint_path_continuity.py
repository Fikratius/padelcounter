"""Offline advisory track-quality control.
No winner or reference coordinates in filtering. Do not equate retained
fragments with one certified game ball or fabricate a bridge.
"""
import argparse,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import ROOT,load
from candidate_funnel_audit import stereo_index,marks_grade

def filter_path(points,mincue=0,maxgap=.12,maxspeed=45,slack=.30,minhits=5):
    rows=sorted(points,key=lambda p:p['frame'])
    if len({p['frame'] for p in rows})!=len(rows):raise ValueError('duplicate leading frames')
    groups=[];cur=[];stats=Counter()
    for p in rows:
        if cur:
            prev=cur[-1];dt=(p['frame']-prev['frame'])/50
            if dt>maxgap+1e-8 or math.dist(p['xyz'],prev['xyz'])>maxspeed*dt+slack:
                if dt<=maxgap+1e-8:stats['incompatibleJump']+=1
                groups.append(cur);cur=[]
        cur.append(p)
    if cur:groups.append(cur)
    kept=[]
    for group in groups:
        if len(group)<minhits:stats['shortFragment']+=len(group);continue
        cues=[p.get('neuralCue') for p in group]
        if any(c is None or not math.isfinite(c) for c in cues):stats['missingCue']+=len(group);continue
        if np.median(cues)<mincue:stats['lowEvidenceFragment']+=len(group);continue
        kept.extend(group)
    return kept,dict(stats,fragments=len(groups),retained=len(kept))
def grade(ref,pts):
    return [marks_grade(ref[str(j+1)],ix) for j,ix in enumerate(stereo_index([dict(observations=[dict(source=p) for p in pts])]))]
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    data=load(a.input);ref=load(ROOT/'real13/anchors.json')
    result=[]
    for w in data['windows']:
        paths=w['paths']['neural64'];r=dict(id=w['id'],baseline=grade(ref[str(w['id'])],paths),variants={})
        for cue in (0,.5,1):
            pts,c=filter_path(paths,cue)
            r['variants'][str(cue)]=dict(counts=c,marks=grade(ref[str(w['id'])],pts),paths=pts)
        result.append(r)
        print(w['id'],json.dumps({k:{'counts':v['counts'],'marks':v['marks']} for k,v in r['variants'].items()}))
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Post-filter on two historical development windows, not independently validated.','Retained disconnected fragments are not a single certified ball trajectory.']),indent=2))
if __name__=='__main__':main()
