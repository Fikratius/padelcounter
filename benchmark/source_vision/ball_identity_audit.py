"""Fixed historical marks audit, plus independent appearance ablations.
Label coordinates are used only for grading, never fitting or ranking.
"""
import json,gzip,sys,math,bisect
from pathlib import Path
from collections import defaultdict
import numpy as np
from stereo import ROOT,load
from source_clock_track_first import read_windows
from mono_tracks import generate
from long_image_paths import build
from long_track_anchor_audit import grade
from ball_identity import features,select,continuity,select_chain,anchor_continuity

def people_at(p,rows):
    if not p.exists():return {}
    with gzip.open(p,'rt') as f:qs=[json.loads(l) for l in f]
    ts=[q['t'] for q in qs];out={}
    for r in rows:
        j=bisect.bisect_left(ts,r['t']);idx=[k for k in (j-1,j) if 0<=k<len(ts)]
        if idx:
            k=min(idx,key=lambda k:abs(ts[k]-r['t']))
            if abs(ts[k]-r['t'])<=.1:out[r['frame']]=qs[k]['players']
    return out

def neural_at(p,cam,fps):
    if not p.exists():return {}
    x=load(p)
    if x['camera']!=cam or abs(x['fps']-fps)>.01 or x['calibration_size']!=[1500,810 if cam=='panasonic' else 1000]:raise ValueError('neural provenance mismatch')
    return {f['frame']:f['detections'] for s in x['segments'] for f in s['frames'] if abs(f['t']-f['frame']/fps)<.01}

def run(a,b,n,out):
    out.mkdir(parents=True,exist_ok=True)
    ref={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    rows=[];totals=defaultdict(lambda:defaultdict(int));neural_totals=defaultdict(lambda:defaultdict(int))
    for ci,(cam,p,fps) in enumerate([('panasonic',a,50),('gopro',b,60000/1001)]):
        key=str(ci+1);items=sorted(ref.items(),key=lambda q:q[1][key][0][0])
        ws=read_windows(p/f'{cam}-ball.jsonl.gz',[(max(0,v[key][0][0]/fps-.35),v[key][-1][0]/fps+.35) for _,v in items])
        nn=neural_at(n/f'{cam}.json',cam,fps)
        for (rid,labels),w in zip(items,ws):
            tr=generate(w,budget=24);base=build(tr);ff=features(w,cal[ci],nn,people_at(p/f'{cam}-players.jsonl.gz',w))
            modes={'length':base['paths'][:1],'local_oracle':tr};diag={}
            for mode in ('motion','appearance','identity'):
                z=select(tr,ff,mode=mode);modes[mode]=[dict(observations=z['observed'])]
                diag[mode]=dict(ambiguous=z['ambiguous'],weak=z['weak'],observed=len(z['observed']),**continuity(z['observed']))
            marks=labels[key];chain=select_chain(tr,ff);chosen=chain['selected'];modes['identity_chain']=[chosen] if chosen else [];modes['identity_chain_oracle']=chain['alternatives'];diag['identity_chain']=dict(status=chain['status'],metrics=chosen['metrics'] if chosen else None,anchorContinuity=anchor_continuity(marks,chosen));scores={k:grade(marks,v) for k,v in modes.items()}
            neural_marks=[m for m in marks if m[0] in nn];ns={k:grade(neural_marks,v) for k,v in modes.items()}
            for dest,table in [(totals,scores),(neural_totals,ns)]:
                for k,v in table.items():
                    for j,val in v.items():dest[k][j]+=val
            row=dict(camera=cam,id=rid,scores=scores,neuralCoveredMarks=len(neural_marks),neuralSubset=ns,diagnostics=diag)
            rows.append(row);print('BALL_IDENTITY_WINDOW '+json.dumps(row),flush=True)
    report=dict(rows=rows,totals=totals,neuralSubsetTotals=neural_totals,limitations=['Historical development marks, 15 px tolerance, not held-out matches.','Neural confidence is available only in archived inference windows; no negative penalty for missing neural evidence.','Area mask proxy and single-view size bounds are heuristic; no independent depth proof.','HOG player proposals unvalidated; torso cue is soft. No racket measurements, no direct reflection classifier.','Per-frame selection and identity-weighted chain selection are distinct. Sparse marks do not certify identity between them. No scoring; offline window context.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('BALL_IDENTITY_AUDIT '+json.dumps(report,allow_nan=False),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
