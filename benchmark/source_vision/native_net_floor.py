"""Joint net/floor vs net/free vs net/unconstrained-second-contact models.
Uses actual original selected image observations, including a mono suffix.
No winner or floor position is supplied as a measurement.
"""
import argparse,json,math,gzip,time
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import rays,load
from surface_pixel_audit import project
from native_ray_net_survey import fit as single_fit
G=np.array([0.,0.,-9.81]);R=.0325
def records(p):
    with gzip.open(p,'rt') as f:
        for line in f:yield json.loads(line)

def two_contact(data,cal,tn,tf,s,kind,phase):
    t,uv,cam,d,O=data;n=len(t);dt=t-tn;D=tf-tn
    if D<.12 or D>.70:return None
    # Position at net: [x, 10+sR, z]. The floor model eliminates
    # v_out_z by requiring the center to reach R at tf. The kink
    # alternative keeps that degree of freedom.
    floor=kind=='floor';size=10 if floor else 11
    H=np.zeros((n,3,size));base=np.zeros((n,3));base[:,1]=10+s*R;base[:,2]=-4.905*dt**2
    H[:,0,0]=1;H[:,2,1]=1
    for j in range(3):H[:,j,2+j]=np.minimum(dt,0)
    post=np.maximum(dt,0);H[:,0,5]=post;H[:,1,6]=post
    if floor:
        H[:,2,1]-=post/D;base[:,2]+=post*(R+4.905*D**2)/D
    else:H[:,2,7]=post
    k=7 if floor else 8
    for j in range(3):H[:,j,k+j]=np.maximum(t-tf,0)
    P=np.eye(3)[None,:,:]-d[:,:,None]*d[:,None,:]
    X=P@H;Y=np.einsum('nij,nj->ni',P,O-base)
    train=np.zeros(n,bool)
    for i in (0,1):
        ids=np.flatnonzero(cam==i);train[ids]=np.arange(len(ids))%4!=phase
    test=~train
    segments=[t<tn,(t>tn)&(t<tf),t>tf]
    if any(sum(train&m)<4 or sum(test&m)<1 for m in segments):return None
    if any(sum((cam==c)&segments[0])<3 or sum((cam==c)&segments[1])<3 for c in (0,1)):return None
    depth=np.linalg.norm(O-np.array([5,10,1]),axis=1);q=None
    for _ in range(3):
        sigma=np.maximum(.008,depth*.0015);w=1/sigma
        if q is not None:
            err=np.linalg.norm(np.einsum('nij,j->ni',X,q)-Y,axis=1)/sigma
            w*=np.sqrt(np.minimum(1,2.5/np.maximum(err,1e-8)))
        A=(X*w[:,None,None])[train].reshape(-1,size);B=(Y*w[:,None])[train].ravel()
        q,_,rank,_=np.linalg.lstsq(A,B,rcond=None)
        if rank<size or not np.isfinite(q).all():return None
        pred=base+np.einsum('nij,j->ni',H,q);depth=np.sum((pred-O)*d,axis=1)
        if min(depth)<1:return None
    p=np.array([q[0],10+s*R,q[1]]);u=q[2:5]
    v=np.array([q[5],q[6],(R-q[1]+4.905*D**2)/D if floor else q[7]])
    pf=p+v*D+.5*G*D**2;vb=v+G*D;va=vb+q[k:k+3]
    physical=bool(R<=p[2]<=.90 and R<=p[0]<=10-R and -s*u[1]>=2 and s*v[1]>=-.15 and s*v[1]<=-s*u[1]*.9 and max(np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(va))<=45 and np.all(s*(pred[:,1]-10)>=-.05) and np.all(pred[:,2]>=-.06) and np.all(pred[:,0]>=-.10) and np.all(pred[:,0]<=10.10))
    if floor:
        physical=physical and vb[2]<=-.5 and va[2]>=.15 and va[2]<=-1.10*vb[2] and math.dist(vb[:2],va[:2])<=2.5 and s*(pf[1]-10)>=R and R<=pf[0]<=10-R
        if not physical:return None
    err=np.zeros(n)
    for i in (0,1):
        ix=cam==i
        if np.any(ix):err[ix]=np.linalg.norm(project(cal[i],pred[ix])-uv[ix],axis=1)
    rms=lambda m:float(np.sqrt(np.mean(err[m]**2)))
    # Estimate local parameter covariance as a diagnostic only, not a
    # calibration certificate. Scale inflation includes measured residual.
    cov=np.linalg.pinv(A.T@A)*max(1,float(np.sum((A@q-B)**2)/max(1,len(B)-size)))
    def p_at_floor(q):
        pp=np.array([q[0],10+s*R,q[1]]);vv=np.array([q[5],q[6],(R-q[1]+4.905*D**2)/D if floor else q[7]])
        return pp+vv*D+.5*G*D**2
    J=np.column_stack([(p_at_floor(q+np.eye(size)[i]*1e-5)-pf)/1e-5 for i in range(size)])
    sig=float(np.sqrt(max(0,np.linalg.eigvalsh(J@cov@J.T)[-1])))
    return dict(kind=kind,netTime=tn,floorTime=tf,netXYZ=p.tolist(),floorXYZ=pf.tolist(),incoming=u.tolist(),postNet=v.tolist(),preFloor=vb.tolist(),postFloor=va.tolist(),floorSigma=sig,trainRms=rms(train),testRms=rms(test),postFloorRms=rms(test&segments[2]),physical=physical,cost=float(np.sum(np.minimum(err[train]**2,36))),counts=[int(sum(m)) for m in segments],postFloorCameras=[int(sum((cam==c)&segments[2])) for c in (0,1)])

def trial(data,cal,tn,tf,s,phase=0,shift=0):
    t,uv,cam,d,O=data;data=(t+shift*(cam==1),uv,cam,d,O);t=data[0]
    best={}
    for nt in np.arange(tn-.025,tn+.026,.01):
        single=single_fit(t,uv,cam,d,O,cal,nt,'net',s,phase)
        if single and ('net_only' not in best or single['cost']<best['net_only']['cost']):best['net_only']=single
        for ft in np.arange(tf-.12,tf+.121,.01):
            if ft<=nt+.12:continue
            for kind in ('floor','kink'):
                f=two_contact(data,cal,nt,ft,s,kind,phase)
                if f and (kind not in best or f['cost']<best[kind]['cost']):best[kind]=f
    return best

def acceptable(b):
    f=b.get('floor')
    if not f or f['trainRms']>3.5 or f['testRms']>3.5 or f['postFloorRms']>3.5 or f['floorSigma']>.25:return False
    k=b.get('kink')
    if not k or k['testRms']<.7*f['testRms']:return False
    n=b.get('net_only')
    # A missing competing net-only fit does not prove a floor. A valid
    # kink model whose center is NOT near floor is a live alternative.
    if n and n['testRms']<=max(f['testRms']*1.35,f['testRms']+.6):return False
    if k['physical'] and k['floorXYZ'][2]>.14 and k['testRms']<=f['testRms']+.5:return False
    return True

def main(a):
    survey=load(a.survey);seeds=[r for r in survey['results'] if r['status']=='net_contact_hypothesis'];clock=load(a.archive/'source-manifest.json')['clock'];cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    tracks=[]
    for c,path in enumerate((a.a,a.b)):
        ids={r['trackPair'][c] for r in seeds};bank={i:[] for i in ids}
        for r in records(path):
            if r['trackId'] not in ids or len(r['ball'])!=1:continue
            t=r['t'] if c==0 else (r['t']-clock['offset']+clock['drift']*clock['center'])/(1+clock['drift'])
            bank[r['trackId']].append([t,*r['ball'][0][:2]])
        tracks.append({k:np.asarray(v) for k,v in bank.items()})
    out=[]
    for r in seeds:
        n=r['models']['net'];tn=r['contactTime'];s=r['side'];z=n['xyz'][2];v=n['post'][2]
        D=(v+math.sqrt(v*v+19.62*(z-R)))/9.81
        tf=tn+D
        data=[]
        for c,tid in enumerate(r['trackPair']):
            tr=tracks[c][tid];w=tr[(tr[:,0]>=tn-.22)&(tr[:,0]<=tf+.16)]
            data.append(w)
        result={'netTime':tn,'projectedFloor':tf,'side':s,'sourceTrackPair':r['trackPair'],'sampleCounts':[len(x) for x in data],'status':'unresolved','scoreEligible':False,'confirmed':False}
        if min(len(x) for x in data)<8 or sum(sum(w[:,0]>tf) for w in data)<5:
            result['status']='post_floor_support_missing';out.append(result);print(result,flush=True);continue
        tt=np.concatenate([w[:,0]-tn for w in data]);uv=np.concatenate([w[:,1:] for w in data]);cam=np.concatenate([np.full(len(w),i) for i,w in enumerate(data)]);d=np.concatenate([rays(c,w[:,1:]) for c,w in zip(cal,data)]);O=np.concatenate([np.tile(c['C'],(len(w),1)) for c,w in zip(cal,data)])
        # Reject a long gap spanning the possible terminal contact,
        # even if the global track ID happens to be the same.
        times=np.sort(tt);after=times[times>=0]
        if len(after)<10 or max(np.diff(after))>.12:
            result['status']='fragmented_suffix';out.append(result);print(result,flush=True);continue
        inp=(tt,uv,cam,d,O);b=trial(inp,cal,0,D,s);result['models']=b
        if acceptable(b):
            vs=[trial(inp,cal,0,D,s,phase=i,shift=shift) for i,shift in ((1,-.008),(2,.008))]
            result['variants']=vs;f=b['floor']
            if all(acceptable(v) and abs(v['floor']['floorTime']-f['floorTime'])<=.06 and math.dist(v['floor']['floorXYZ'],f['floorXYZ'])<=.20 for v in vs):
                result.update(status='net_then_floor_hypothesis',floorTime=tn+f['floorTime'],conditionalWinnerSide=-s)
        out.append(result)
        print(round(tn,3),result['status'],{k:(round(v['trainRms'],2),round(v['testRms'],2),v.get('floorXYZ')) for k,v in b.items()},flush=True)
    summary={'results':out,'counts':dict(Counter(r['status'] for r in out)),'limitations':['Original source camera tracks only, not physical SWOOSH.','Both contacts model-assisted; no confirmed score.','No winner labels used. Coverage and same-ball/active-rally status not certified.']}
    a.out.write_text(json.dumps(summary,indent=2));print(summary['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('survey','archive','calibration','a','b','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
