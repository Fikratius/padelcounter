"""Preserve bounded measured stereo alternatives in the original source journal.
No model-only observations; no score or identity certification.
"""
import argparse,gzip,json,itertools
from collections import defaultdict,deque,Counter
from pathlib import Path
import numpy as np
from stereo import ROOT,load
from source_clock_track_first import at,evaluate
from mono_tracks import generate

def records(p):
    with gzip.open(p,'rt') as f:
        for l in f:yield json.loads(l)

def key(p):
    return (p['frame'],p['gopro_frame'],tuple(p['a']),tuple(p['b']))

def alternatives(hs,limit=4):
    rows=defaultdict(dict)
    for h in hs:
        for o in h['observations']:
            p=o['source']; k=key(p)
            q=dict(p,fitReprojectionMean=h['reprojectionMean'],fitSupport=len(h['observations']))
            old=rows[o['frame']].get(k)
            if old is None or q['fitReprojectionMean']<old['fitReprojectionMean']:rows[o['frame']][k]=q
    return {f:sorted(ps.values(),key=lambda p:(p['fitReprojectionMean'],-p['fitSupport'],p['sep']))[:limit] for f,ps in rows.items()}

def run(archive,a,b,out,limit=0):
    m=load(archive/'source-manifest.json');clock=m['clock']
    if not clock.get('accepted'):raise ValueError('source clock rejected')
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    ar=records(a);br=records(b);base=records(archive/'source-and-virtual.jsonl.gz')
    q=deque();nxt=next(br,None);c=Counter();out.mkdir(parents=True,exist_ok=True)
    total=min(limit,m['frames']) if limit else m['frames']
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        while c['frames']<total:
            aa=list(itertools.islice(ar,min(100,total-c['frames'])))
            if not aa:raise ValueError('source truncated')
            d=at(clock,(aa[0]['t']+aa[-1]['t'])/2);lo=aa[0]['t']+d-.15;hi=aa[-1]['t']+d+.15
            while q and q[0]['t']<lo:q.popleft()
            while nxt is not None and nxt['t']<=hi:
                if nxt['t']>=lo:q.append(nxt)
                nxt=next(br,None)
            A=generate([dict(frame=x['frame'],t=x['t'],candidates=x['ball']) for x in aa],budget=8)
            B=generate([dict(frame=x['frame'],t=x['t'],candidates=x['ball']) for x in q],budget=8) if q else []
            _,hs=evaluate(A,B,cal,d,cap=32) if A and B else (0,[])
            alts=alternatives(hs);c['fitHypotheses']+=len(hs)
            for x in aa:
                r=next(base);assert r['frame']==x['frame']==c['frames']
                mode=r['modes']['rate-aware'];p=(mode.get('source') or {}).get('p')
                extra=[v for v in alts.get(x['frame'],[]) if p is None or key(v)!=key(p)]
                # At most four total candidates including the archived leading measurement.
                mode['sourceAlternatives']=[dict(v,readyAt=x['t']+.30) for v in extra[:4-int(p is not None)]]
                n=len(mode['sourceAlternatives']);c['alternativeCandidates']+=n;c['alternativeFrames']+=int(n>0);c['newSourceFrames']+=int(n>0 and p is None);c['multiSourceFrames']+=int(n+int(p is not None)>1);c['frames']+=1
                f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if c['frames']%1000==0:print('MULTI_STEREO_PROGRESS',dict(c),flush=True)
    m.update(frames=total,duration=total/50,sourceCoverageCertified=False,sourceAlternatives=True,limited=bool(limit))
    (out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    (out/'multi-stereo-report.json').write_text(json.dumps(dict(c),indent=2));print('MULTI_STEREO_DONE',dict(c),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','out'):p.add_argument(k,type=Path)
    p.add_argument('--limit',type=int,default=0);a=p.parse_args();run(a.archive,a.a,a.b,a.out,a.limit)
