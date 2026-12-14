"""Short-clock native Panasonic / all raw GoPro candidate refusion.
Window selection is development diagnostic; no reference pixels/winners
participate in candidate selection. No model-only position exported.
"""
import argparse,bisect,json,gzip,math
from collections import Counter
from pathlib import Path
import numpy as np
from stereo import ROOT,load,pair
from terminal_ray_recovery import records
from joint_neural_lag_ab import inverse
from direct_pair_beam import beam
from joint_neural_stereo import cue
from first_point_pair_filter import grade

def main(a):
    w=load(a.native)['windows'];clock=load(a.archive/'source-manifest.json')['clock']
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    inside=lambda t:any(q['start']-.03<=t<=q['end']+.03 for q in w)
    A={};B=[];base={}
    for r in records(a.rawa):
        if r['t']>1022.1:break
        if inside(r['t']):A[r['frame']]=r
    for r in records(a.rawb):
        t=inverse(r['t'],clock)
        if t>1022.1:break
        if inside(t):B.append(r)
    bt=[inverse(r['t'],clock) for r in B]
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        if r['t']>1022.1:break
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if inside(r['t']) and p:base[r['frame']]=p
    patches={};reports=[]
    for q in w:
        c=Counter();rows={};fresh={};s,e=q['start'],q['end']
        for k,cs in q['nativeCandidates'].items():
            fr=int(k);t=fr/50;j=bisect.bisect_left(bt,t);js=[i for i in (j-1,j) if 0<=i<len(B)]
            if not js:continue
            k=min(js,key=lambda i:abs(bt[i]-t));b=B[k];dt=bt[k]-t
            if abs(dt)>.010:continue
            # Preserve the exact pixel coordinate and provenance of each
            # original proposal; archive score is only a ranking prior.
            ar=A.get(fr);raw=ar['ball'] if ar else []
            ps=pair(cs,b['ball'],cal,fr,b['frame'],dt)
            c['geometricPairs']+=len(ps);ready=max(t+.02,inverse(b['readyAt'],clock))
            ni={tuple(p[:2]):i for i,p in enumerate(cs)};bi={tuple(p[:2]):i for i,p in enumerate(b['ball'])}
            for p in ps:
                i=ni[tuple(p['a'])];j=bi[tuple(p['b'])]
                d=[math.dist(p['a'],x[:2]) for x in raw]
                ai=int(np.argmin(d)) if d else None
                sa=ar['scores'][ai] if ai is not None and d[ai]<=1.5 else .5
                sb=b['scores'][j]
                p.update(rawIndices=[i,j],neuralCue=(cue(sa if sa is not None else .5)+cue(sb if sb is not None else .5))/2,readyAt=ready,nativeResolutionProposal=True,identityCertified=False,calibrationCertified=False,scoreEligible=False)
                p['rank']=p['neuralCue']-6*p['sep']
            ranked=sorted(ps,key=lambda p:-p['rank']);keep=ranked[:28]
            for p in ps:
                if len(keep)>=32:break
                if p not in keep:keep.append(p)
            rows[fr]=keep;fresh[fr]=ready
        new={}
        # 160ms core, 140ms context either side. Each target has at most
        # 300ms lookahead; all anchor readiness checked before use.
        for lo in range(round(s*50),round(e*50)+1,8):
            hi=lo+8;left=max(round(s*50),lo-7);right=min(round(e*50),hi+6)
            limit=lo/50+.35
            rr=[];available=[]
            for fr in range(left,right+1):
                if fr not in rows or fresh[fr]>limit:continue
                ps=rows[fr];available.append(fresh[fr])
                if fr in base and base[fr].get('readyAt',fr/50)<=limit:
                    p=dict(base[fr],rawIndices=[-1,-1],neuralCue=1.0);ps=[p];available.append(p.get('readyAt',fr/50))
                rr.append((fr/50,ps))
            if len(rr)<6:continue
            a1,fs=beam(rr,width=24);a2,_=beam(rr,width=48)
            ready=max(available,default=lo/50)
            for f in fs:
                if sum(p['rawIndices']==[-1,-1] for p in f)<2:continue
                for p in f:
                    fr=p['frame'];other=a2.get(fr)
                    if not lo<=fr<hi or fr in base or not other or other['rawIndices']!=p['rawIndices']:continue
                    if p['sep']>.09 or ready>fr/50+.35:continue
                    new[fr]=dict(p,readyAt=max(fr/50,ready),recovery='short_native_raw_refusion')
        patches.update(new);c['added']=len(new);reports.append(dict(id=q['id'],start=s,end=e,counts=dict(c),paths=list(new.values())))
        print(q['id'],dict(c),flush=True)
    # Marks only after all choices.
    refs={}
    for name in ('real13/anchors.json','real15/anchors.json'):refs.update(load(ROOT/name))
    for q in reports:
        if str(q['id']) in refs:
            old={k:p for k,p in base.items() if q['start']<=k/50<=q['end']}
            q['baselineMarks']=grade(old,refs[str(q['id'])]);q['addedMarks']=grade({**old,**{p['frame']:p for p in q['paths']}},refs[str(q['id'])])
    a.report.write_text(json.dumps(dict(windows=reports,added=len(patches),scoreEligible=False,limitations=['Actual native Panasonic proposals and archived raw GoPro candidates.','Two dependent beam searches and measured-anchor support; not independent identity proof.','Short availability bound from archive clocks, not measured compute latency.','Nominated development windows, no winner labels in selection.']),indent=2))
    n=0
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for r in records(a.archive/'source-and-virtual.jsonl.gz'):
            assert r['frame']==n;n+=1
            if r['frame'] in patches:
                assert not r['modes']['rate-aware'].get('source')
                r['modes']['rate-aware']['source']={'p':patches[r['frame']]}
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    m=load(a.archive/'source-manifest.json');assert n==m['frames'];m.update(nativeRawRefusionDiagnostic=True,sourceCoverageCertified=False)
    (a.out/'source-manifest.json').write_text(json.dumps(m,indent=2));print('export',n,len(patches),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('native','archive','calibration','rawa','rawb','out','report'):p.add_argument(k,type=Path)
    main(p.parse_args())
