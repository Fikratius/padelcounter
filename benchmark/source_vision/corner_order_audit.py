"""Competing floor/wall order directly in two original image streams.
Simplified ballistic flight with separate normal impulses at floor and end
glass. No manual winner or reference outcome in fitting. Not a certificate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from stereo import ROOT,load
from surface_pixel_audit import project
from async_contact_recovery import read_track
R=.0325
def times(q,kind):
    t=q[0];d=q[1] if kind!='corner' else 0
    return (t,t+d) if kind=='floor_first' else (t+d,t)
def path(t,q,kind):
    tf,tw=times(q,kind);t=np.asarray(t);dy=t-tw;dz=t-tf
    # q[2:]: x at origin, vx, inward/outward normal velocity magnitudes.
    return np.c_[q[2]+q[3]*t,R+dy*np.where(dy<0,-q[4],q[5]),R+dz*np.where(dz<0,-q[6],q[7])-4.905*dz**2]
def fit(data,cal,kind):
    lo=np.array([.08,0 if kind=='corner' else .004,0,-15,.3,.2,.3,.2])
    hi=np.array([.60,1e-8 if kind=='corner' else .28,10,15,35,30,35,25])
    train=[np.arange(len(t))%4!=0 for t,u in data];test=[~m for m in train]
    def residual(q,masks):
        return np.concatenate([(project(c,path(t[m],q,kind))-uv[m]).ravel() for c,(t,uv),m in zip(cal,data,masks)])
    fits=[]
    for t in (.20,.30,.40,.48):
        for d in (.02,.08,.15):
            q=np.clip([t,d,5.6,-2,12,8,7,5],lo+1e-10,hi-1e-10)
            r=least_squares(lambda q:residual(q,train),q,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=350)
            fits.append(r)
    q=min(fits,key=lambda r:r.cost).x;tf,tw=times(q,kind)
    # Reject models lacking observed support before and after both impacts.
    support=[dict(before=int(sum(t<min(tf,tw))),between=int(sum((t>min(tf,tw))&(t<max(tf,tw)))),after=int(sum(t>max(tf,tw)))) for t,u in data]
    dense=np.linspace(min(t[0] for t,u in data),max(t[-1] for t,u in data),200);xyz=path(dense,q,kind)
    rms=lambda r:float(np.sqrt(np.sum(r*r)/(len(r)/2)))
    physical=bool(np.all(xyz[:,1]>=R-.015) and np.all(xyz[:,2]>=R-.015) and np.all(xyz[:,0]>=0) and np.all(xyz[:,0]<=10) and q[5]<=q[4]+.5 and q[7]<=q[6]+.5)
    return dict(kind=kind,floorTime=float(tf),glassTime=float(tw),floorXYZ=path([tf],q,kind)[0].tolist(),glassXYZ=path([tw],q,kind)[0].tolist(),trainRms=rms(residual(q,train)),testRms=rms(residual(q,test)),parameters=q.tolist(),support=support,physical=physical,confirmed=False)
def main():
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','legacy','joint','out'):p.add_argument(k,type=Path)
    a=p.parse_args();clock=load(a.archive/'source-manifest.json')['clock']
    # Nominated near-end-glass interval after examining the measured track.
    s,e=393.06,393.86
    data=[read_track(f,cam,tid,s,e,clock)[0] for cam,f,tid in [(0,a.a,280982),(1,a.b,328837)]]
    result=[]
    for name,c in [('legacy',load(a.legacy)),('joint',load(a.joint))]:
        for shift in (-.016,-.008,0,.008,.016):
            dd=[data[0],(data[1][0]+shift,data[1][1])]
            for k in ('floor_first','glass_first','corner'):
                r=fit(dd,c,k);r.update(calibration=name,clockShift=shift,floorTime=r['floorTime']+s,glassTime=r['glassTime']+s)
                result.append(r)
                print(name,shift,k,'test',round(r['testRms'],3),'physical',r['physical'],'floor',round(r['floorTime'],4),'glass',round(r['glassTime'],4),'zglass',round(r['glassXYZ'][2],3),'support',r['support'],flush=True)
    a.out.write_text(json.dumps(dict(id=22,start=s,end=e,samples=[len(t) for t,u in data],fits=result,confirmed=False,scoreEligible=False,limitations=['Selected track identity uncertain; approximate calibration and clock.','Simplified normal restitution and constant tangential speed; neglect spin and friction.','A corner model is not independent proof of simultaneous contact.','No winner or manual label used in fitting.']),indent=2))
if __name__=='__main__':main()
