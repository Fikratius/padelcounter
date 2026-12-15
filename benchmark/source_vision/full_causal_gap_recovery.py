"""Full-archive, label-blind extension of causal_pixel_recovery.

Select missing frames only when nearby existing, deadline-available source
pairs support a flight. Fit with disjoint holdouts, reselect actual image
pixels in both cameras and check reconstructed depth. Do not recursively
use the new points as anchors. Stored availability, not wall-clock latency.
"""
import argparse,bisect,gzip,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load
from terminal_ray_recovery import records
from causal_pixel_recovery import fit,pick
from joint_neural_lag_ab import inverse
from async_rays import triangulate

def run(a):
    started=time.monotonic();m=load(a.archive/'source-manifest.json');clock=m['clock']
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    base={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if p:base[r['frame']]=p
    idx=sorted(base);targets={};cnt=Counter()
    for fr in range(m['frames']):
        if fr in base:continue
        t=fr/50;cnt['empty']+=1
        anchors=[base[k] for k in idx[bisect.bisect_left(idx,fr-12):bisect.bisect_right(idx,fr+8)] if base[k].get('readyAt',k/50)<=t+.35+1e-8 and base[k].get('sep',1)<=.135]
        if len(anchors)<5 or min(abs(p['frame']-fr) for p in anchors)>4 or anchors[-1]['frame']-anchors[0]['frame']<5:continue
        cnt['anchored']+=1
        fs=[fit(anchors,cal,t,phase) for phase in (0,1)]
        if any(f is None for f in fs):continue
        q0,q1=[f[0] for f in fs]
        if np.linalg.norm(q0[:3]-q1[:3])>.12 or np.linalg.norm(q0[3:]-q1[3:])>3:continue
        cnt['stableFlight']+=1
        targets[fr]=(anchors,fs)
    print('nomination',dict(cnt),flush=True)
    A={}
    for r in records(a.rawa):
        if r['frame'] in targets:A[r['frame']]=r
    B=[];bt=[];wanted=set(targets)
    for r in records(a.rawb):
        t=inverse(r['t'],clock)
        if any(k in wanted for k in (round(t*50)-1,round(t*50),round(t*50)+1)):
            B.append(r);bt.append(t)
    print('raw',len(A),len(B),flush=True)
    patches={}
    for fr,(anchors,fs) in targets.items():
        t=fr/50;r=A.get(fr);j=bisect.bisect_left(bt,t);js=[k for k in (j-1,j) if 0<=k<len(bt)]
        if not r or not js:continue
        k=min(js,key=lambda k:abs(bt[k]-t));b=B[k];dt=bt[k]-t
        if abs(dt)>.010 or max(r['readyAt'],inverse(b['readyAt'],clock))>t+.35:continue
        cnt['rawAvailable']+=1
        q0,q1=[f[0] for f in fs];picks=[(pick(r,cal[0],0,q),pick(b,cal[1],dt,q)) for q in (q0,q1)]
        if any(x is None for p in picks for x in p):continue
        if [x[0] for x in picks[0]]!=[x[0] for x in picks[1]]:continue
        cnt['pixelAgreement']+=1
        ia,ib=[x[0] for x in picks[0]];aa,bb=r['ball'][ia][:2],b['ball'][ib][:2]
        ts=[triangulate(aa,bb,cal,0,dt,q,0) for q in (q0,q1)]
        if any(q is None or q['sep']>.08 or q['rayCondition']>45 or np.linalg.norm(np.array(q['xyz'])-f[:3])>.16 for q,f in zip(ts,(q0,q1))):continue
        if math.dist(ts[0]['xyz'],ts[1]['xyz'])>.08:continue
        p=ts[0]
        if not (0<=p['xyz'][0]<=10 and 0<=p['xyz'][1]<=20 and -.025<=p['xyz'][2]<=7):continue
        ready=max([r['readyAt'],inverse(b['readyAt'],clock),t]+[p.get('readyAt',p['frame']/50) for p in anchors])
        p.update(frame=fr,gopro_frame=b['frame'],a=aa,b=bb,rawIndices=[ia,ib],readyAt=ready,source='model_assisted_two_source_rays',identityCertified=False,calibrationCertified=False,scoreEligible=False,anchorFrames=[q['frame'] for q in anchors],fitRms=[q[1] for q in fs],recovery='full_causal_gap')
        patches[fr]=p;cnt['recovered']+=1
    print('recovery',dict(cnt),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    n=0
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for r in records(a.archive/'source-and-virtual.jsonl.gz'):
            assert r['frame']==n;n+=1
            if r['frame'] in patches:
                assert not r['modes']['rate-aware'].get('source')
                r['modes']['rate-aware']['source']={'p':patches[r['frame']]}
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert n==m['frames']
    m.update(fullCausalGapDiagnostic=True,sourceCoverageCertified=False)
    (a.out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    focus=[]
    for q in load(a.reference)['rows']:
        if not q['outcome']:continue
        t=q['outcome']['terminalTime'];focus.append({'id':q['id'],'added':sum(abs(fr/50-t)<=.75 for fr in patches)})
    report=dict(frames=n,counts=dict(cnt),focus=focus,seconds=time.monotonic()-started,paths=list(patches.values()),scoreEligible=False,limitations=['Actual selected pixel proposals, model-assisted depth, no recursive anchors.','Stored availability bound, not measured execution latency.','No winner or terminal label enters selection.','No identity or calibration certification.'])
    a.report.write_text(json.dumps(report,indent=2));print('done',dict(cnt),focus,report['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','reference','out','report'):p.add_argument(k,type=Path)
    run(p.parse_args())
