"""Offline diagnostic using actual asynchronously sampled image coordinates.
No labels of winners, no publication of model-assisted XYZ as observations.
"""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from stereo import ROOT,load
from surface_pixel_audit import project
from async_rays import triangulate
G=np.array([0.,0.,-9.81]);R=.0325

def model(t,q,kind):
    t=np.asarray(t)
    if kind=='free':return q[:3]+t[:,None]*q[3:6]+.5*t[:,None]**2*G
    tc,x,y,z=q[:4];d=t-tc
    return np.array([x,y,z])+d[:,None]*np.where(d[:,None]<0,q[4:7],q[7:10])+.5*d[:,None]**2*G

def fit(data,cal,kind,center,seeds,cut=None):
    if kind=='free':
        lo=[0,0,-.2,-45,-45,-45];hi=[10,20,7,45,45,45]
        starts=[seeds[0][:3]+seeds[0][3:6]]
    else:
        lo=[center-.14,0,0,0,-45,-45,-45,-45,-45,-45]
        hi=[center+.14,10,20,7,45,45,45,45,45,45]
        if kind=='floor':
            lo[3]=R-1e-7;hi[3]=R+1e-7;hi[6]=-.1;lo[9]=.1
        if kind=='net':
            lo[2]=10-R-1e-7;hi[2]=10-R+1e-7;lo[3]=R;hi[3]=.88;lo[5]=.1;hi[8]=0
        starts=[q for q in seeds[1:]]
    masks=[(np.arange(len(t))%4!=0)&(t<=cut if cut is not None else True) for t,uv in data]
    tests=[(np.arange(len(t))%4==0)&(t<=cut if cut is not None else True) for t,uv in data]
    def residual(q,masks):
        return np.concatenate([(project(c,model(t[m],q,kind))-uv[m]).ravel() for c,(t,uv),m in zip(cal,data,masks) if m.any()])
    fits=[]
    for seed in starts:
        q=np.minimum(np.maximum(seed,np.array(lo)+1e-9),np.array(hi)-1e-9)
        r=least_squares(lambda q:residual(q,masks),q,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=180)
        fits.append((float(r.cost),r.x))
    _,q=min(fits,key=lambda z:z[0]);test=residual(q,tests);train=residual(q,masks)
    pred=lambda z:float(np.sqrt(np.sum(z*z)/(len(z)/2)))
    dense=np.linspace(min(t[0] for t,u in data),max(t[-1] for t,u in data),200)
    pp=model(dense,q,kind)
    tail=[t>cut if cut is not None else np.zeros(len(t),bool) for t,u in data]
    tail_r=pred(residual(q,tail)) if any(m.any() for m in tail) else None
    return dict(kind=kind,parameters=q.tolist(),trainRms=pred(train),testRms=pred(test),tailRms=tail_r,minimumZ=float(pp[:,2].min()),contactT=float(q[0]) if kind!='free' else None,contactXYZ=q[1:4].tolist() if kind!='free' else None,confirmed=False)

def read_track(file,cam,tid,start,end,clock):
    ts=[];uv=[];frames=[]
    with gzip.open(file,'rt') as f:
        for r in map(json.loads,f):
            t=r['t'] if cam==0 else (r['t']-clock['offset']+clock['drift']*clock['center'])/(1+clock['drift'])
            if t>end:break
            if t>=start and r['trackId']==tid and r['ball']:
                ts.append(t-start);uv.append(r['ball'][0][:2]);frames.append(r['frame'])
    return (np.asarray(ts),np.asarray(uv)),frames

def comp_pairs(rows,cal,fit_result,origin):
    q=np.array(fit_result['parameters']);kind=fit_result['kind'];out=[]
    for t,p in rows:
        ta=t-origin;tb=ta+p['clockResidual']
        if kind!='free' and (ta-q[0])*(tb-q[0])<=0:continue
        pos=model(np.array([ta]),q,kind)[0]
        if kind=='free':velocity=q[3:6]+G*ta
        else:velocity=q[4:7] if ta<q[0] else q[7:10];velocity=velocity+G*(ta-q[0])
        raw=triangulate(p['a'],p['b'],cal,ta,tb)
        fixed=triangulate(p['a'],p['b'],cal,ta,tb,np.r_[pos,velocity],ta)
        if raw is None or fixed is None:continue
        out.append(dict(t=t,frame=p['frame'],rawGap=raw['sep'],compensatedGap=fixed['sep'],rawXYZ=raw['xyz'],compensatedXYZ=fixed['xyz'],modelDisplacement=float(np.linalg.norm(np.array(raw['xyz'])-fixed['xyz'])),observed=False,modelAssisted=True))
    return out

def main():
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','output'):p.add_argument(k,type=Path)
    a=p.parse_args();clock=load(a.archive/'source-manifest.json')['clock'];cal=load(ROOT/'calibration.json');cal_np=[{k:np.asarray(v) for k,v in c.items()} for c in cal]
    windows=[(36,676.96,677.70,459015,578530,.35,'floor',[[4.5,4,.8,2,-8,-3],[.35,5,.9,R,2,-9,-3,2,-5,3],[.32,5,.9,R,2,-9,-4,2,-6,3]]),(52,1020.38,1021.40,710811,866544,.485,'net',[[4.5,5.3,1.9,-2,8,0],[.485,3.5,9.9675,.55,-2,10,-5,-.5,-2,1],[.52,3.5,9.9675,.55,-2,9,-4,-1,-1,-2]])]
    base={i:[] for i,*_ in windows}
    with gzip.open(a.archive/'source-and-virtual.jsonl.gz','rt') as f:
        for r in map(json.loads,f):
            if r['t']>1021.4:break
            for i,s,e,*_ in windows:
                p0=(r['modes']['rate-aware'].get('source') or {}).get('p')
                if p0 and s<=r['t']<=e:base[i].append((r['t'],p0))
    out=[]
    for i,s,e,ida,idb,c,kind,seeds in windows:
        data=[read_track(file,cam,tid,s,e,clock)[0] for cam,file,tid in [(0,a.a,ida),(1,a.b,idb)]]
        # Fit only the two-view period, then test the monocular tail and refit.
        cut=min(t[-1] for t,uv in data)
        fits=[]
        for shift in (-.008,0,.008):
            dd=[data[0],(data[1][0]+shift,data[1][1])]
            for k in ('free',kind,'kink'):
                f0=fit(dd,cal,k,c,seeds,cut=cut);f1=fit(dd,cal,k,c,seeds)
                fits.append(dict(clockShift=shift,stereoPeriod=f0,allRays=f1))
        nominal=next(q['stereoPeriod'] for q in fits if q['clockShift']==0 and q['stereoPeriod']['kind']==kind)
        pairs=comp_pairs(base[i],cal_np,nominal,s)
        q=dict(id=i,start=s,end=e,samples=[len(t) for t,u in data],lastTwoViewTime=s+cut,monoTailSamples=[int(sum(t>cut)) for t,u in data],fits=fits,compensatedPairs=pairs,confirmed=False,scoreEligible=False)
        out.append(q)
        print('AUDIT',i,'samples',q['samples'],'mono',q['monoTailSamples'],'pairs',len(pairs),flush=True)
        for f in fits:
            z=f['stereoPeriod'];w=f['allRays'];print(f['clockShift'],z['kind'],'test',round(z['testRms'],3),'tail',z['tailRms'],'all test',round(w['testRms'],3),'contact',w['contactXYZ'],'minz',w['minimumZ'],flush=True)
        if pairs:print('GAPS',float(np.median([p['rawGap'] for p in pairs])),float(np.median([p['compensatedGap'] for p in pairs])),'shift',float(np.median([p['modelDisplacement'] for p in pairs])),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
