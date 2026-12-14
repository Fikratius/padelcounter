"""Full-clock, track-ID-aware refusion of the two selected original 2D journals.
Rebuild all pair associations instead of reusing the archived stereo choices.
No reference labels. Local 2D identity is not a certified game-ball identity.
This inexpensive mode is not raw neural-candidate MHT.
"""
import argparse,json,gzip,math
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load,rays
from source_clock_track_first import at
from terminal_ray_recovery import records

def arrays(rows,cal):
    n=len(rows);uv=np.zeros((n,2));valid=np.zeros(n,bool);ids=np.full(n,-1,np.int64)
    t=np.array([r['t'] for r in rows])
    for i,r in enumerate(rows):
        if r['frame']!=i or i and t[i]<=t[i-1]:raise ValueError('bad input clock')
        if r['ball'] and isinstance(r.get('trackId'),int):
            uv[i]=r['ball'][0][:2];valid[i]=True;ids[i]=r['trackId']
    u=np.zeros((n,3));u[valid]=rays(cal,uv[valid])
    return t,uv,u,valid,ids

def pairs(a,b,cal,clock):
    ta,ua,u,va,ia=a;tb,ub,v,vb,ib=b
    target=ta+clock['offset']+clock['drift']*(ta-clock['center'])
    j=np.searchsorted(tb,target);j=np.clip(j,1,len(tb)-1)
    j=np.where(abs(tb[j-1]-target)<abs(tb[j]-target),j-1,j)
    dt=tb[j]-target
    A,B=[q['C'] for q in cal];w=A-B;vv=v[j]
    d=np.sum(u*vv,axis=1);den=np.maximum(1-d*d,1e-8)
    da=u@w;db=vv@w
    s=(db*d-da)/den;t=(db-da*d)/den
    p=A+s[:,None]*u;q=B+t[:,None]*vv
    xyz=(p+q)/2;gap=np.linalg.norm(p-q,axis=1);angle=np.arcsin(np.sqrt(np.clip(den,0,1)))
    ok=va&vb[j]&(abs(dt)<=.010)&(s>7)&(t>7)&(gap<.09)&(angle>=.05)
    ok&=np.all((xyz>=np.array([-.2,-.18,-.05]))&(xyz<=np.array([10.2,20.2,7.])),axis=1)
    return dict(j=j,dt=dt,xyz=xyz,gap=gap,angle=angle,ok=ok,idsA=ia,idsB=ib[j])

def local_support(p,ta):
    # All real positions, no interpolation. Require the same pair of track
    # identities on neighboring frames; a short robust constant-acceleration
    # fit is advisory. Retain one-sided support near a contact as well.
    x=p['xyz'];ok=p['ok'];a=p['idsA'];b=p['idsB'];idx=np.flatnonzero(ok)
    keep=np.zeros(len(ta),bool);residual=np.full(len(ta),np.nan);support=np.zeros(len(ta),int)
    for i in idx:
        l=np.searchsorted(idx,i-7);r=np.searchsorted(idx,i+8)
        q=idx[l:r];q=q[(a[q]==a[i])&(b[q]==b[i])]
        best=None
        for z in (q,q[q<=i],q[q>=i]):
            if len(z)<5 or ta[z[-1]]-ta[z[0]]<.075 or np.max(np.diff(ta[z]))>.085:continue
            t=ta[z]-ta[i];X=np.c_[np.ones(len(z)),t]
            y=x[z].copy();y[:,2]+=.5*9.81*t*t
            c=np.linalg.lstsq(X,y,rcond=None)[0]
            speed=np.linalg.norm(c[1]);err=np.linalg.norm(X@c-y,axis=1)
            if not .6<=speed<=45 or np.median(err)>.16 or np.quantile(err,.9)>.38:continue
            ei=float(np.linalg.norm(c[0]-x[i]))
            if ei>.30:continue
            rank=(len(z),-float(np.median(err)))
            if best is None or rank>best[0]:best=(rank,ei,len(z))
        if best:keep[i]=True;residual[i]=best[1];support[i]=best[2]
    return keep,residual,support

def run(a):
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    m=load(a.archive/'source-manifest.json');clock=m['clock']
    if not clock.get('accepted'):raise ValueError('uncertain clock not accepted')
    A=arrays(list(records(a.a)),cal[0]);B=arrays(list(records(a.b)),cal[1])
    if len(A[0])!=m['frames']:raise ValueError('incomplete A')
    p=pairs(A,B,cal,clock);keep,residual,support=local_support(p,A[0])
    a.out.mkdir(parents=True,exist_ok=True)
    stats=Counter();windows={36:Counter(),52:Counter()};dt=p['dt']
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(a.archive/'source-and-virtual.jsonl.gz')):
            if i!=r['frame']:raise ValueError('archive frame gap')
            mode=r['modes']['rate-aware'];old=(mode.get('source') or {}).get('p');q=None
            stats['frames']+=1;stats['old']+=bool(old);stats['geometricPairs']+=bool(p['ok'][i]);stats['refused']+=bool(keep[i])
            if keep[i]:
                j=int(p['j'][i]);q=dict(xyz=p['xyz'][i].tolist(),sep=float(p['gap'][i]),a=A[1][i].tolist(),b=B[1][j].tolist(),frame=i,gopro_frame=j,clockResidual=float(dt[i]),angle=float(p['angle'][i]),source='two_source_rays',readyAt=float(A[0][i]+.30),trackIds=[int(p['idsA'][i]),int(p['idsB'][i])],localFitResidual=float(residual[i]),localFitSupport=int(support[i]),identityCertified=False,calibrationCertified=False)
                stats['newOnly']+=not bool(old)
            if old and not q:stats['oldOnly']+=1
            for ident,(s,e) in [(36,(677.06,677.70)),(52,(1020.38,1021.14))]:
                if s<=r['t']<=e:windows[ident]['old']+=bool(old);windows[ident]['new']+=bool(q)
            mode['source']={'p':q} if q else None;mode.pop('sourceAlternatives',None);mode['observations']=[]
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert stats['frames']==m['frames']
    m.update(sourceCoverageCertified=False,calibrationCertified=False,refusionDiagnostic=True)
    (a.out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    report=dict(counts=dict(stats),windows={i:dict(q) for i,q in windows.items()},scoreEligible=False,identityCertified=False,limitations=['One preselected 2D candidate per camera frame; no raw neural candidate alternatives.','Local flight gate not independently validated, may lose impacts.','Prior clock and approximate calibration not certified.','Offline fit uses neighboring future frames.'])
    (a.out/'refusion-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','a','b','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
