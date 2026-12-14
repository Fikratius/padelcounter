"""02 diagnostic: use archived scored pixel candidates before 2D pruning.
No labels used in reconstruction; historical marks evaluated afterwards.
Bounded candidate bank, not new image inference or certified identity.
"""
import argparse,json,gzip,math
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import ROOT,load
from terminal_ray_recovery import records
from source_clock_track_first import at,evaluate
from mono_tracks import generate
from mono_stereo import assemble
from multi_stereo_export import alternatives,key

def bank(r):
    if len(r['ball'])!=len(r['scores']):raise ValueError('bad score count')
    rank=sorted(range(len(r['ball'])),key=lambda i:-(r['scores'][i] if r['scores'][i] is not None else .5))
    ids=list(dict.fromkeys(rank[:12]+list(range(min(4,len(rank))))))
    return [r['ball'][i] for i in ids]

def load_windows(p,windows,scored):
    out={i:[] for i,s,e in windows};end=max(e for i,s,e in windows)
    for r in records(p):
        if r['t']>end:break
        for i,s,e in windows:
            if s<=r['t']<=e:out[i].append(dict(frame=r['frame'],t=r['t'],candidates=bank(r) if scored else r['ball'],allCandidates=r['ball']))
    return out

def grade(marks,rows,k):
    idx={r['frame']:r[k] for r in rows}
    c=Counter(correct=0,wrong=0,missing=0,outside=0)
    for fr,x,y in marks:
        if fr not in idx:c['outside']+=1;continue
        ps=idx[fr]
        c['missing' if not ps else 'correct' if min(math.dist((x,y),p[:2]) for p in ps)<=15 else 'wrong']+=1
    return dict(c)

def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    m=load(a.archive/'source-manifest.json');clock=m['clock']
    # Targeted evaluation windows, not a match-wide detector policy.
    windows=[(10,156.4,158.0),(20,355.8,357.5)]
    wb=[(i,s+at(clock,s)-.10,e+at(clock,e)+.10) for i,s,e in windows]
    sa=load_windows(a.a,windows,False);sb=load_windows(a.b,wb,False)
    ra=load_windows(a.rawa,windows,True);rb=load_windows(a.rawb,wb,True)
    updates={};reports=[]
    for i,s,e in windows:
        d=at(clock,(s+e)/2)
        r=dict(id=i,start=s,end=e,models={})
        for name,A,B in [('selected',sa[i],sb[i]),('raw_bank',ra[i],rb[i])]:
            AA=generate(A,budget=10);BB=generate(B,budget=10)
            _,hs=evaluate(AA,BB,cal,d,cap=64);tr,amb=assemble(hs)
            selected={o['frame']:o['source'] for h in tr for o in h['observations']}
            alts=alternatives(hs)
            r['models'][name]=dict(tracklets=[len(AA),len(BB)],hypotheses=len(hs),selectedPairs=len(selected),candidateFrames=len(alts),ambiguous=amb)
            if name=='raw_bank':
                # Choose a leading pair only via track assembly, never via labels.
                for fr,p in selected.items():
                    updates[fr]=dict(p,readyAt=e+.2,identityCertified=False,calibrationCertified=False,recovery='bounded_raw_candidate_refusion')
        # Grade only once both reconstruction paths are complete.
        ref=load(ROOT/'real13/anchors.json')[str(i)]
        r['marks']={cam:dict(selected=grade(ref[str(k+1)],x,'candidates'),rawBank=grade(ref[str(k+1)],y,'candidates'),allRaw=grade(ref[str(k+1)],y,'allCandidates')) for k,(cam,x,y) in enumerate([('panasonic',sa[i],ra[i]),('gopro',sb[i],rb[i])])}
        reports.append(r);print(json.dumps(r),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(a.archive/'source-and-virtual.jsonl.gz')):
            assert i==r['frame']
            mode=r['modes']['rate-aware']
            if i in updates and not mode.get('source'):
                mode['source']={'p':updates[i]};counts['added']+=1
            counts['frames']+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert counts['frames']==m['frames']
    m.update(sourceCoverageCertified=False,calibrationCertified=False,terminalCandidateDiagnostic=True)
    (a.out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    report=dict(counts=dict(counts),windows=reports,confirmed=False,scoreEligible=False,limitations=['Two historical development windows.','Raw bank reuses archived scores; no new model training.','Window-end readyAt is offline latency, not real-time guarantee.','No known winner used in reconstruction.'])
    (a.out/'candidate-report.json').write_text(json.dumps(report,indent=2));print('DONE',dict(counts))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','a','b','rawa','rawb','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
