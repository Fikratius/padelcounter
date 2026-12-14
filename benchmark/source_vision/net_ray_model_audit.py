"""Compare continuous and net-constrained paths using asynchronous original rays.
This is a conditional offline model test, not verified contact evidence.
"""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from surface_pixel_audit import project
from stereo import ROOT,load
from source_clock_track_first import at
G=np.array([0.,0.,-9.81])

def path(t,q,mode):
    if mode=='free':
        return q[:3]+t[:,None]*q[3:6]+.5*t[:,None]**2*G
    tc,x,z=q[:3];before=q[3:6];after=q[6:9]
    y=9.9675 if mode=='net' else q[9]
    d=t-tc
    return np.array([x,y,z])+d[:,None]*np.where(d[:,None]<0,before,after)+.5*d[:,None]**2*G

def fit(data,cal,mode):
    if mode=='free':
        seeds=[[4.5,5.3,1.9,-2,8,0]];lo=[0,0,-.1,-45,-45,-45];hi=[10,20,7,45,45,45]
    else:
        lo=[.35,0,.0325,-45,.1,-45,-45,-45,-45];hi=[.8,10,.88,45,45,45,45,0,45]
        if mode=='unconstrained_kink':
            hi[2]=7;hi[7]=45;lo+=[0];hi+=[20]
        seeds=[[tc,3.5,.5,-2,8,-4,-1,-1,-2]+([9.8] if mode!='net' else []) for tc in (.45,.52,.59,.65)]
    train=[np.arange(len(t))%4!=0 for t,uv in data]
    def residual(q,training):
        return np.concatenate([(project(c,path(t[m],q,mode))-uv[m]).ravel() for c,(t,uv),m in zip(cal,data,train if training else [~x for x in train])])
    results=[]
    for seed in seeds:
        r=least_squares(lambda q:residual(q,True),np.asarray(seed),bounds=(lo,hi),max_nfev=140)
        results.append((float(r.fun@r.fun),r.x))
    ss,q=min(results,key=lambda z:z[0]);test=residual(q,False);N=sum(int(m.sum())*2 for m in train)
    return dict(mode=mode,trainRms=float(np.sqrt(ss/(N/2))),testRms=float(np.sqrt((test@test)/(len(test)/2))),bic=float(N*np.log(max(ss/N,1e-12))+len(q)*np.log(N)),parameters=q.tolist(),contactTime=float(q[0]+1020.38) if mode!='free' else None,contactHeight=float(q[2]) if mode!='free' else None,confirmed=False)

def main():
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','output'):p.add_argument(k,type=Path)
    a=p.parse_args();clock=load(a.archive/'source-manifest.json')['clock'];cal=load(ROOT/'calibration.json')
    start=1020.38;end=1021.14;data=[]
    for file,cam,tid in [(a.a,0,710811),(a.b,1,866544)]:
        ts=[];uv=[]
        with gzip.open(file,'rt') as f:
            for r in map(json.loads,f):
                # exact affine inverse of the archived camera clock
                t=r['t'] if cam==0 else (r['t']-clock['offset']+clock['drift']*clock['center'])/(1+clock['drift'])
                if t>end:break
                if start<=t and r['trackId']==tid and r['ball']:
                    ts.append(t-start);uv.append(r['ball'][0][:2])
        data.append((np.array(ts),np.array(uv)))
    out=[]
    for shift in (-.008,0,.008):
        shifted=[data[0],(data[1][0]+shift,data[1][1])]
        out.append(dict(clockShift=shift,samples=[len(t) for t,uv in shifted],fits=[fit(shifted,cal,m) for m in ('free','net','unconstrained_kink')]))
    a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
