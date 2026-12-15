"""Reference-blind asynchronous source-ray contact competition.
Original selected image track measurements, not reprojected source XYZ.
Candidate windows come from reconstructed source approaching the net and
external 2D event proposals; no outcome labels enter fitting.
"""
import argparse,json,math,gzip,time
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import rays,load
from surface_pixel_audit import project
G=np.array([0.,0.,-9.81]);R=.0325
def records(p):
    with gzip.open(p,'rt') as f:
        for line in f:yield json.loads(line)

def fit(t,uv,cam,d,O,cal,tc,kind,side,phase=0):
    # Joint linear ray-space fit at fixed impact time. Model parameters
    # are metric, with a robust reweighting on original transverse rays.
    dt=t-tc;n=len(t);kink=kind!='free'
    axes=[0,1,2] if kind in ('free','kink') else [0,2] if kind=='net' else [0,1]
    fixed=np.zeros(3)
    if kind=='net':fixed[1]=10+side*R
    if kind=='floor':fixed[2]=R
    base=fixed[None,:]+.5*dt[:,None]**2*G
    H=np.zeros((n,3,len(axes)+(6 if kink else 3)))
    for i,j in enumerate(axes):H[:,j,i]=1
    for j in range(3):
        H[:,j,len(axes)+j]=dt*(dt<=0 if kink else 1)
        if kink:H[:,j,len(axes)+3+j]=dt*(dt>0)
    P=np.eye(3)[None,:,:]-d[:,:,None]*d[:,None,:]
    X=P@H;Y=np.einsum('nij,nj->ni',P,O-base)
    train=np.zeros(n,bool)
    for k in (0,1):
        ids=np.flatnonzero(cam==k);train[ids]=np.arange(len(ids))%4!=phase
    test=~train
    if sum(test)<4 or kink and any(sum(train&(dt*sign>0))<4 for sign in (-1,1)):return None
    depth=np.maximum(3,np.linalg.norm(O-np.array([5,10,1]),axis=1));q=None
    for _ in range(2):
        sig=np.maximum(.008,depth*.0015)
        w=1/sig
        if q is not None:
            err=np.linalg.norm(np.einsum('nij,j->ni',X,q)-Y,axis=1)/sig
            w*=np.sqrt(np.minimum(1,2.5/np.maximum(err,1e-8)))
        A=(X*w[:,None,None])[train].reshape(-1,H.shape[-1]);B=(Y*w[:,None])[train].ravel()
        q,_,rank,_=np.linalg.lstsq(A,B,rcond=None)
        if rank<len(q) or not np.isfinite(q).all():return None
        pred=base+np.einsum('nij,j->ni',H,q);depth=np.sum((pred-O)*d,axis=1)
        if min(depth)<1:return None
    p=fixed.copy();p[axes]=q[:len(axes)]
    a=q[len(axes):len(axes)+3];b=q[-3:]
    physical=bool(max(np.linalg.norm(a),np.linalg.norm(b))<=45 and not (np.any(pred[:,2]<-.07) or np.any(pred[:,2]>7.2) or np.any(pred[:,0]<-.25) or np.any(pred[:,0]>10.25) or np.any(pred[:,1]<-.25) or np.any(pred[:,1]>20.25)))
    if kind in ('net','floor') and not physical:return None
    if kind=='net':
        if not R<=p[2]<=.90 or not R<=p[0]<=10-R or -side*a[1]<2 or side*b[1]<-.15 or side*b[1]>-side*a[1]*.9 or np.linalg.norm(b)>22 or np.any(side*(pred[:,1]-10)<-.06):return None
    if kind=='floor':
        if a[2]>-.5 or b[2]<.2 or -b[2]/a[2]>1.15 or not 0<=p[0]<=10 or not 0<=p[1]<=20:return None
    err=np.zeros(n)
    for k in (0,1):
        ix=cam==k
        err[ix]=np.linalg.norm(project(cal[k],pred[ix])-uv[ix],axis=1)
    rms=lambda x:float(np.sqrt(np.mean(err[x]**2)))
    return {'kind':kind,'t':float(tc),'xyz':p.tolist(),'pre':a.tolist(),'post':b.tolist(),'trainRms':rms(train),'testRms':rms(test),'peak':float(err.max()),'cost':float(np.sum(np.minimum(err[train]**2,36))), 'samples':n,'physicalWithinWindow':physical,'confirmed':False}

def survey(data,cal,seed,side,shift=0,phase=0):
    tt,uv,cam,d,O=data;t=tt+shift*(cam==1)
    # Search all plausible times, not a single annotated contact time.
    free=fit(t,uv,cam,d,O,cal,seed,'free',side,phase)
    best={}
    for tc in np.arange(seed-.20,seed+.201,.01):
        if any(min(sum((cam==k)&(t<tc)),sum((cam==k)&(t>tc)))<3 for k in (0,1)):continue
        for kind in ('net','floor','kink'):
            q=fit(t,uv,cam,d,O,cal,tc,kind,side,phase)
            if q and (kind not in best or q['cost']<best[kind]['cost']):best[kind]=q
    if free:best['free']=free
    return best

def stable_net(b):
    n=b.get('net')
    if not n or n['testRms']>3.5 or n['trainRms']>3.5 or n['peak']>10:return False
    f=b.get('free')
    if not f or f['testRms']<max(1.35*n['testRms'],n['testRms']+.6):return False
    floor=b.get('floor')
    if floor and floor['testRms']<=n['testRms']+.35:return False
    kink=b.get('kink')
    if kink and kink['testRms']<.7*n['testRms']:return False
    return True

def main(a):
    started=time.monotonic();clock=load(a.archive/'source-manifest.json')['clock']
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    src=[]
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if p:src.append((r['t'],p))
    ts=np.array([t for t,p in src]);xyz=np.array([p['xyz'] for t,p in src])
    seeds=[]
    # Blind source seed: any low near-net measured position whose same-side
    # predecessor approaches net. Dedup consecutive observations in .55s.
    for i in range(1,len(src)):
        t=ts[i];p=xyz[i];s=int(np.sign(p[1]-10));dt=t-ts[i-1]
        if not s or not .009<=dt<=.12 or np.sign(xyz[i-1,1]-10)!=s or abs(p[1]-10)>1.4 or not -.05<=p[2]<=1.3:continue
        v=(p-xyz[i-1])/dt
        if -s*v[1]<1.5 or np.linalg.norm(v)>45:continue
        d=abs(p[1]-10)/(-s*v[1])
        if d>.35:continue
        q={'t':float(t+d),'side':s,'source':'source_inward_flight'}
        if seeds and q['side']==seeds[-1]['side'] and abs(q['t']-seeds[-1]['t'])<.55:continue
        seeds.append(q)
    for mode,c in load(a.external)['results'].items():
        if mode!='source_pixels':continue
        for e in c['awards']:
            if e['reason']=='net':seeds.append({'t':e['t'],'side':-e['winnerSide'],'source':'external_net_proposal'})
    seeds.sort(key=lambda q:q['t'])
    merged=[]
    for q in seeds:
        if not merged or q['side']!=merged[-1]['side'] or q['t']-merged[-1]['t']>.30:merged.append(q)
    print('seeds',len(seeds),'dedup',len(merged),flush=True)
    # Load original independent per-camera temporal tracks, once.
    tracks=[]
    for k,path in enumerate((a.a,a.b)):
        bank={}
        for r in records(path):
            if len(r['ball'])!=1 or r['trackId'] is None:continue
            t=r['t'] if k==0 else (r['t']-clock['offset']+clock['drift']*clock['center'])/(1+clock['drift'])
            bank.setdefault(r['trackId'],[]).append([t,*r['ball'][0][:2]])
        tracks.append({k:np.asarray(v) for k,v in bank.items()})
    counts=Counter();results=[]
    for n,q in enumerate(merged):
        t=q['t'];s=q['side'];counts['seeds']+=1
        lo,hi=np.searchsorted(ts,[t-.60,t+.60]);near=src[lo:hi]
        ids=Counter(tuple(p['trackIds']) for _,p in near if p.get('trackIds') and len(p['trackIds'])==2 and all(x is not None for x in p['trackIds']))
        if not ids:counts['no_source_track_pair']+=1;results.append({**q,'status':'no_source_track_pair','models':{}});continue
        pair,num=ids.most_common(1)[0]
        if num<3 or any(k not in tr for k,tr in zip(pair,tracks)):counts['no_track_support']+=1;results.append({**q,'status':'no_track_support','models':{}});continue
        data=[]
        for k,tid in enumerate(pair):
            tr=tracks[k][tid];w=tr[(tr[:,0]>=t-.38)&(tr[:,0]<=t+.38)]
            if len(w)<8 or w[-1,0]-w[0,0]<.16 or np.max(np.diff(w[:,0]))>.16:break
            data.append(w)
        if len(data)!=2:counts['pixel_support']+=1;results.append({**q,'status':'pixel_support','models':{}});continue
        tt=np.concatenate([w[:,0] for w in data]);uv=np.concatenate([w[:,1:] for w in data])
        cam=np.concatenate([np.full(len(w),i) for i,w in enumerate(data)]);d=np.concatenate([rays(c,w[:,1:]) for c,w in zip(cal,data)]);O=np.concatenate([np.tile(c['C'],(len(w),1)) for c,w in zip(cal,data)])
        # Use local clock for numerical conditioning.
        inp=(tt-t,uv,cam,d,O);counts['fitted']+=1
        # Several windows handle a nearby unrelated contact. Selection is
        # developmental (not independent held-out performance).
        scales=[]
        for radius in (.24,.30,.38):
            mask=np.abs(inp[0])<=radius
            if min(sum(mask&(cam==k)) for k in (0,1))<8:continue
            local=tuple(v[mask] for v in inp)
            b=survey(local,cal,0,s)
            scales.append((radius,b,local))
        result={**q,'trackPair':pair,'sourcePairSupport':num,'counts':[len(w) for w in data],
                'scales':[{'radius':radius,'models':b} for radius,b,_ in scales],
                'models':scales[-1][1] if scales else {},'status':'unresolved'}
        good=[(radius,b,local) for radius,b,local in scales if stable_net(b)]
        if good:
            counts['nominal_fit']+=1
            radius,b,local=min(good,key=lambda x:x[1]['net']['testRms'])
            n0=b['net']
            result['models']=b;result['radius']=radius
            variants=[survey(local,cal,0,s,shift=delta,phase=phase) for delta,phase in ((-.008,1),(.008,2))]
            result['variants']=variants
            consistent=[b for _,b,_ in good if abs(b['net']['t']-n0['t'])<=.06 and math.dist(b['net']['xyz'],n0['xyz'])<=.25]
            if len(consistent)>=2 and all(stable_net(v) and abs(v['net']['t']-n0['t'])<=.06 and math.dist(v['net']['xyz'],n0['xyz'])<=.25 for v in variants):
                result['status']='net_contact_hypothesis';counts['stable_net']+=1
                result['contactTime']=t+n0['t']
            else:counts['unstable']+=1
        results.append(result)
        if (n+1)%100==0:print('survey',n+1,dict(counts),flush=True)
    # Historical reference only used after inference.
    ref=load(a.reference)['rows'];focus=[]
    for q in ref:
        if not q['outcome']:continue
        t=q['outcome']['terminalTime'];rr=[x for x in results if abs(x['t']-t)<=1]
        focus.append({'id':q['id'],'t':t,'seedCount':len(rr),'fits':[{'t':x['t'],'status':x['status'],'contactTime':x.get('contactTime'),'models':x['models']} for x in rr]})
    out={'counts':dict(counts),'results':results,'focus':focus,'seconds':time.monotonic()-started,'limitations':['Reference-blind candidate nomination, original selected pixels and approximate original calibration.','Source track pair association not certified. Net contact hypothesis does not prove rally closure.','No synthetic depth or winner inserted; no output admitted as confirmed score.','Full archive, external 2D proposals only in first labelled portion. Clock perturbation ±8ms is not complete calibration uncertainty.']}
    a.out.write_text(json.dumps(out,indent=2))
    print('done',dict(counts),[(q['id'],q['seedCount'],[r['status'] for r in q['fits']]) for q in focus],out['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','a','b','external','reference','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
