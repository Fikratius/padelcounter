"""Recover genuine original-camera pixel pairs around short measured flights.
No reference winner/coordinate in candidate selection. Compensated XYZ is
model-assisted, not a sensor certificate. Fit using only available anchors.
"""
import argparse,bisect,gzip,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load,rays,ROOT
from mono_stereo import projection
from async_rays import triangulate
from terminal_ray_recovery import records
from joint_neural_lag_ab import inverse
from source_clock_track_first import at
from first_point_pair_filter import grade
G=np.array([0.,0.,-9.81])
def fit(anchors,cal,t,phase):
    # Hold out every third anchor in both views; the two phases share
    # data but test sensitivity to missing distinct frame pairs.
    times=[];uvs=[];mats=[];rhs=[]
    for j,c in enumerate(cal):
        ts=np.array([p['frame']/50+(p['clockResidual'] if j else 0)-t for p in anchors])
        uv=np.array([p['b' if j else 'a'] for p in anchors])
        train=np.arange(len(ts))%3!=phase
        u=rays(c,uv[train]);M=np.eye(3)[None,:,:]-u[:,:,None]*u[:,None,:]
        d=ts[train]
        mats.append(np.concatenate([M,d[:,None,None]*M],axis=2).reshape(-1,6))
        rhs.append(np.einsum('nij,nj->ni',M,c['C']-.5*d[:,None]**2*G).ravel())
        times.append(ts);uvs.append(uv)
    X,Y=np.concatenate(mats),np.concatenate(rhs)
    q,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
    if rank<6 or not 1<=np.linalg.norm(q[3:])<=40:return None
    if np.any(q[:3]<[-.05,-.05,-.035]) or np.any(q[:3]>[10.05,20.05,7]):return None
    err=[]
    for c,ts,uv in zip(cal,times,uvs):
        d=projection(c,q[:3]+ts[:,None]*q[3:]+.5*ts[:,None]**2*G)-uv
        er=np.linalg.norm(d,axis=1)
        if np.max(er)>6 or np.sqrt(np.mean(er**2))>3:return None
        err.extend(er.tolist())
    return q,float(np.sqrt(np.mean(np.square(err))))
def pick(r,c,t,q):
    if not r['ball']:return None
    p=q[:3]+t*q[3:]+.5*t*t*G
    uv=projection(c,[p])[0];xs=np.asarray(r['ball'])[:,:2]
    d=np.linalg.norm(xs-uv,axis=1)
    conf=np.array([.5 if s is None else s for s in r['scores']])
    rank=np.argsort(np.where(conf>=.2,d,1e9))
    j=rank[0]
    if conf[j]<.2 or d[j]>3.5:return None
    # Do not let two different spatial candidates tie. Near-duplicate
    # proposals within a pixel are the same image evidence.
    others=[k for k in rank[1:] if conf[k]>=.2 and np.linalg.norm(xs[j]-xs[k])>1.5]
    if others and d[others[0]]-d[j]<.7:return None
    return int(j),float(d[j])
def run(a):
    wins=[(0,0,90),(12,194.8,197.0),(20,355.4,357.6),(52,1019.6,1021.7)]
    m=load(a.archive/'source-manifest.json');clock=m['clock']
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    def inside(t):return any(s-.3<=t<=e+.3 for _,s,e in wins)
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
    idx=sorted(base);patches={};report=[]
    for ident,s,e in wins:
        c=Counter();new={}
        for fr in range(round(s*50),round(e*50)+1):
            t=fr/50
            if fr in base:continue
            c['empty']+=1
            r=A.get(fr);j=bisect.bisect_left(bt,t)
            js=[k for k in (j-1,j) if 0<=k<len(bt)]
            if not r or not js:continue
            k=min(js,key=lambda k:abs(bt[k]-t));b=B[k];dt=bt[k]-t
            if abs(dt)>.010 or max(r['readyAt'],inverse(b['readyAt'],clock))>t+.35:continue
            anchors=[base[k] for k in idx[bisect.bisect_left(idx,fr-12):bisect.bisect_right(idx,fr+8)] if base[k].get('readyAt',k/50)<=t+.35 and base[k].get('sep',1)<=.135]
            # Require anchors on at least two separate clocks, near target.
            if len(anchors)<5 or min(abs(p['frame']-fr) for p in anchors)>4 or anchors[-1]['frame']-anchors[0]['frame']<5:continue
            c['anchored']+=1
            qs=[fit(anchors,cal,t,phase) for phase in (0,1)]
            if any(q is None for q in qs):continue
            q0,q1=[q[0] for q in qs]
            if np.linalg.norm(q0[:3]-q1[:3])>.12 or np.linalg.norm(q0[3:]-q1[3:])>3:continue
            c['stableFlight']+=1
            picks=[(pick(r,cal[0],0,q),pick(b,cal[1],dt,q)) for q in (q0,q1)]
            if any(x is None for p in picks for x in p):continue
            if [x[0] for x in picks[0]]!=[x[0] for x in picks[1]]:continue
            ia,ib=[x[0] for x in picks[0]]
            aa,bb=r['ball'][ia][:2],b['ball'][ib][:2]
            # Reconstruct from the actual two chosen pixels. The correction
            # is model-assisted; do not export a predicted XYZ with no rays.
            ts=[triangulate(aa,bb,cal,0,dt,q,0) for q in (q0,q1)]
            if any(q is None or q['sep']>.08 or q['rayCondition']>45 or np.linalg.norm(np.array(q['xyz'])-f[:3])>.16 for q,f in zip(ts,(q0,q1))):continue
            if math.dist(ts[0]['xyz'],ts[1]['xyz'])>.08:continue
            p=ts[0]
            if not (0<=p['xyz'][0]<=10 and 0<=p['xyz'][1]<=20 and -.025<=p['xyz'][2]<=7):continue
            ready=max([r['readyAt'],inverse(b['readyAt'],clock),t]+[p.get('readyAt',p['frame']/50) for p in anchors])
            p.update(frame=fr,gopro_frame=b['frame'],a=aa,b=bb,rawIndices=[ia,ib],readyAt=ready,source='model_assisted_two_source_rays',identityCertified=False,calibrationCertified=False,scoreEligible=False,anchorFrames=[q['frame'] for q in anchors],fitRms=[q[1] for q in qs])
            patches[fr]=p;new[fr]=p;c['recovered']+=1
        report.append(dict(id=ident,start=s,end=e,counts=dict(c),paths=list(new.values())))
        print(ident,dict(c),flush=True)
    # Historical development marks used only after reconstruction.
    marks={}
    for file in ('real13/anchors.json','real15/anchors.json'):
        p=ROOT/file
        if p.exists():marks.update(load(p))
    for w in report:
        s,e=w['start'],w['end'];old={k:p for k,p in base.items() if s<=k/50<=e};new={p['frame']:p for p in w['paths']}
        if str(w['id']) in marks:
            w['baselineMarks']=grade(old,marks[str(w['id'])]);w['updatedMarks']=grade({**old,**new},marks[str(w['id'])])
    a.report.write_text(json.dumps(dict(windows=report,added=len(patches),scoreEligible=False,limitations=['Short model-assisted pair recovery, no independent identity proof.','350ms availability bound uses existing archive timestamps, not measured source runtime.','Focused first 90 seconds and three historical development intervals, not a full-game reference.']),indent=2))
    n=0
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for r in records(a.archive/'source-and-virtual.jsonl.gz'):
            assert r['frame']==n;n+=1
            if r['frame'] in patches:
                assert not r['modes']['rate-aware'].get('source')
                r['modes']['rate-aware']['source']={'p':patches[r['frame']]}
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert n==m['frames']
    m.update(causalPixelRecoveryDiagnostic=True,sourceCoverageCertified=False)
    (a.out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    print('export',n,len(patches),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','out','report'):p.add_argument(k,type=Path)
    run(p.parse_args())
