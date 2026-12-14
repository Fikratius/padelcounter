"""Compete smooth flight and side-wall impulses in original asynchronous pixels.
Diagnostic only: flexible acceleration is not a measurement of ball spin.
No human outcomes in fitting. Surface positions are nominal, not surveyed.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from stereo import ROOT,load
from surface_pixel_audit import project
from async_contact_recovery import read_track
R=.0325
def path(t,q,mode):
    t=np.asarray(t)
    if mode.startswith('smooth'):
        a=np.array([0,0,-9.81]) if mode=='smooth_g' else q[6:9]
        return q[:3]+t[:,None]*q[3:6]+.5*t[:,None]**2*a
    d=t-q[0]
    a=np.array([0,0,-9.81]) if mode=='wall_g' else q[10:13]
    return q[1:4]+d[:,None]*np.where(d[:,None]<0,q[4:7],q[7:10])+.5*d[:,None]**2*a
def fit(data,cal,mode,seed,center):
    if mode.startswith('smooth'):
        lo=[-.3,0,-.1,-40,-40,-40];hi=[10.3,20,7,40,40,40]
        init=[seed]
    else:
        lo=[center-.055,R-1e-8,0,R,-40,-40,-40,.05,-40,-40]
        hi=[center+.055,R+1e-8,20,4,-.05,40,40,40,40,40]
        init=[[center, R,seed[1]+seed[4]*center,seed[2]+seed[5]*center,-2,seed[4],seed[5],2,seed[4],seed[5]]]
    if mode.endswith('a'):
        lo += [-6,-6,-16];hi += [6,6,-3];init=[q+[0,0,-9.81] for q in init]
    train=[np.arange(len(t))%4!=0 for t,u in data]
    def residual(q,masks):
        return np.concatenate([(project(c,path(t[m],q,mode))-uv[m]).ravel() for c,(t,uv),m in zip(cal,data,masks)])
    fits=[]
    for q in init:
        q=np.clip(q,np.asarray(lo)+1e-10,np.asarray(hi)-1e-10)
        fits.append(least_squares(lambda q:residual(q,train),q,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=250))
    q=min(fits,key=lambda r:r.cost).x
    rms=lambda r:float(np.sqrt(np.sum(r*r)/(len(r)/2)))
    dense=np.linspace(min(t[0] for t,u in data),max(t[-1] for t,u in data),200);xyz=path(dense,q,mode)
    support=None if mode.startswith('smooth') else [[int(sum(t<q[0])),int(sum(t>q[0]))] for t,u in data]
    physical=bool(np.all(xyz[:,0]>=R-.06) and np.all(xyz[:,2]>=R-.06) and np.all(xyz[:,1]>=0) and np.all(xyz[:,1]<=20))
    if support is not None:physical=physical and all(min(s)>=3 for s in support)
    return dict(model=mode,testRms=rms(residual(q,[~m for m in train])),trainRms=rms(residual(q,train)),physical=physical,minX=float(xyz[:,0].min()),contactTime=None if support is None else float(q[0]),contactXYZ=None if support is None else q[1:4].tolist(),support=support,parameters=q.tolist(),confirmed=False)
def main():
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','legacy','joint','out'):p.add_argument(k,type=Path)
    a=p.parse_args();clock=load(a.archive/'source-manifest.json')['clock']
    # Event windows derived from previous boundary candidates, not user labels.
    specs=[('43m',2624.70,2625.04,1889404,2263272,[.27,1.48,2.,-.8,4,0],.10),('61m_first',3671.48,3671.72,2633269,3155585,[.5,5.3,.15,-2,0,4],.12),('61m_second',3671.68,3671.94,2633269,3155585,[.2,5.7,.62,-1,-1,4],.10)]
    result=[]
    for ident,s,e,ia,ib,seed,center in specs:
        data=[read_track(f,cam,tid,s,e,clock)[0] for cam,f,tid in [(0,a.a,ia),(1,a.b,ib)]]
        report=dict(id=ident,start=s,end=e,samples=[len(t) for t,u in data],fits=[])
        if min(report['samples'])<8:result.append(report);continue
        for name,c in [('legacy',load(a.legacy)),('joint',load(a.joint))]:
            for shift in (-.016,-.008,0,.008,.016):
                dd=[data[0],(data[1][0]+shift,data[1][1])]
                for k in ('smooth_g','smooth_a','wall_g','wall_a'):
                    r=fit(dd,c,k,seed,center)
                    if r['contactTime'] is not None:r['contactTime']+=s
                    r.update(calibration=name,clockShift=shift);report['fits'].append(r)
                print(ident,name,shift,[(q['model'],round(q['testRms'],2),q['physical'],round(q['minX'],3)) for q in report['fits'][-4:]],flush=True)
        result.append(report)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(windows=result,scoreEligible=False,limitations=['Short selected-track windows; approximate camera geometry and clock.','Flexible constant acceleration is not spin measurement.','No independent contact or identity certificate.','Each candidate tested separately, not proof of two contacts.']),indent=2))
if __name__=='__main__':main()
