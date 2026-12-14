"""Model alternatives across missing selected source pairs, tested with raw
monocular image proposals. Model depth remains unmeasured; no export."""
import argparse,json,math,bisect
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import load
from mono_stereo import projection
from global_rally_graph import read_all
from source_clock_track_first import at
from joint_neural_lag_ab import inverse
G=np.array([0.,0.,-9.81]);R=.0325
SURF=[('floor',2,R,1),('net_near',1,10-R,-1),('net_far',1,10+R,1),('back_near',1,R,1),('back_far',1,20-R,-1),('side_left',0,R,1),('side_right',0,10-R,-1)]
def fit(ts,xyz,t0,knot=None,surface=None):
    d=np.asarray(ts)-t0;X=np.c_[np.ones(len(d)),d]
    if knot is not None:X=np.c_[X,np.maximum(0,d-(knot-t0))]
    y=np.asarray(xyz)-.5*d[:,None]**2*G
    c=np.linalg.lstsq(X,y,rcond=None)[0]
    if surface:
        _,axis,plane,sign=surface;k=knot-t0
        C=np.array([1.,k,0.]);rhs=plane-.5*k*k*G[axis]
        Q=np.linalg.pinv(X.T@X);den=C@Q@C
        if den<1e-10:return None
        c[:,axis]+=Q@C*(rhs-C@c[:,axis])/den
        v0=c[1]+k*G;v1=v0+c[2]
        if v0[axis]*sign>=-1 or v1[axis]*sign<.15 or -v1[axis]/v0[axis]>1.15:return None
        z=(C@c+.5*k*k*G)[2]
        if 'net' in surface[0] and not .03<=z<=.94:return None
        if 'back' in surface[0] and not .03<=z<=3.9:return None
    def pos(t):
        d=np.asarray(t)-t0;v=c[0]+d[...,None]*c[1]+.5*d[...,None]**2*G
        if knot is not None:v=v+np.maximum(0,np.asarray(t)-knot)[...,None]*c[2]
        return v
    def vel(t):
        d=np.asarray(t)-t0;v=c[1]+d[...,None]*G
        if knot is not None:v=v+(np.asarray(t)>=knot)[...,None]*c[2]
        return v
    rms=float(np.sqrt(np.mean(np.sum((pos(ts)-xyz)**2,axis=1))))
    grid=np.linspace(min(ts),max(ts),40);p=pos(grid)
    if rms>.18 or np.any(np.linalg.norm(vel(grid),axis=1)>45) or np.any(p<[-.06,-.06,-.04]) or np.any(p>[10.06,20.06,7]):return None
    return pos,rms
def evaluate(path,A,B,cal,clock):
    ts=[p['frame']/50 for p in path];out=[];counts=Counter()
    for i in range(4,len(path)-3):
        lo,hi=ts[i-1:i+1];gap=hi-lo
        if not .08<=gap<=.65:continue
        counts['gaps']+=1
        left=path[i-4:i];right=path[i:i+4]
        if max(np.diff([p['frame']/50 for p in left]))>.081 or max(np.diff([p['frame']/50 for p in right]))>.081:counts['fragmented_anchors']+=1;continue
        x=np.array([p['xyz'] for p in left+right]);t=np.array([p['frame']/50 for p in left+right])
        banks=[]
        for camera,rows in enumerate([A,B]):
            q=[(r['t'] if camera==0 else inverse(r['t'],clock),r) for r in rows if lo-.04< (r['t'] if camera==0 else inverse(r['t'],clock)) <hi+.04]
            q=[(u,r) for u,r in q if lo+1e-8<u<hi-1e-8]
            banks.append(q)
        if sum(map(len,banks))<5:counts['no_gap_pixels']+=1;continue
        models=[('free',None,None)]
        for knot in np.linspace(lo+.015,hi-.015,max(2,math.ceil(gap/.035))):
            models.extend((surf[0],float(knot),surf) for surf in SURF)
        ranked=[]
        for kind,knot,surf in models:
            model=fit(t,x,lo,knot,surf)
            if model is None:continue
            pos,rms=model;hits=[];errors=[];frames=0
            for camera,rows in enumerate(banks):
                if not rows:continue
                pred=projection(cal[camera],pos([u for u,r in rows]))
                for (u,r),uv in zip(rows,pred):
                    if not r['ball']:continue
                    cand=np.asarray(r['ball'])[:,:2];d=np.linalg.norm(cand-uv,axis=1)
                    conf=np.array([v if v is not None else .5 for v in r['scores']])
                    ids=np.flatnonzero((d<=5)&(conf>=.2));frames+=1
                    if not len(ids):continue
                    j=min(ids,key=lambda j:d[j])
                    errors.append(float(d[j]));hits.append(dict(camera=camera,frame=r['frame'],t=u,index=int(j),uv=cand[j].tolist(),residual=float(d[j])))
            if len(hits)<5 or len(hits)<.45*frames:continue
            # Penalize complexity and unobserved frames; pixels are selected
            # by the model so this is not an independent holdout.
            cost=8*rms+.15*float(np.mean(errors))+.08*(frames-len(hits))+(1.0 if knot is not None else 0)
            ranked.append(dict(kind=kind,knot=knot,cost=cost,anchorRms=rms,pixelRms=float(np.sqrt(np.mean(np.square(errors)))),hits=hits,frames=frames))
        ranked.sort(key=lambda q:q['cost'])
        if not ranked:counts['no_supported_model']+=1;continue
        best=ranked[0];rivals=[q for q in ranked if q['cost']<=best['cost']+.5]
        ambiguous=any(q['kind']!=best['kind'] or q['knot'] is not None and best['knot'] is not None and abs(q['knot']-best['knot'])>.06 for q in rivals)
        counts['ambiguous' if ambiguous else 'conditional_model']+=1
        out.append(dict(interval=[lo,hi],status='ambiguous' if ambiguous else 'conditional_model',models=ranked[:4],confirmed=False,scoreEligible=False))
    return dict(counts=counts,gaps=out,scoreEligible=False)
def main(a):
    g=load(a.graph);wins=[(w['id'],w['start'],w['end']) for w in g['windows']]
    clock=load(a.archive/'source-manifest.json')['clock'];cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    A=read_all(a.rawa,wins);B=read_all(a.rawb,[(i,s+at(clock,s)-.03,e+at(clock,e)+.03) for i,s,e in wins])
    result=[]
    for w in g['windows']:
        i=w['id'];p=w['agreementPath'];r=evaluate(p,A[i],B[i],cal,clock);result.append(dict(id=i,**r));print(i,dict(r['counts']),flush=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Raw original mono pixels are model-selected, not independent validation.','Only gaps 80–650ms with four adjacent anchors on each side.','Competing gravity and surface models, no racket proof or spin.','No additional measured 3D positions exported.']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('graph','archive','calibration','rawa','rawb','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
