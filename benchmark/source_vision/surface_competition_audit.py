"""Offline competing-contact fits from original asynchronous image tracks.
No winner labels. Contact hypotheses never qualify as observed events.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from stereo import load
from surface_pixel_audit import project
from async_contact_recovery import read_track
G=np.array([0.,0.,-9.81]);R=.0325
def path(t,q,kind):
    t=np.asarray(t)
    if kind=='free':return q[:3]+t[:,None]*q[3:6]+.5*t[:,None]**2*G
    d=t-q[0]
    return q[1:4]+d[:,None]*np.where(d[:,None]<0,q[4:7],q[7:10])+.5*d[:,None]**2*G
def fit(data,cal,kind,center,pos,velocity):
    if kind=='free':
        lo=[-.3,-.3,-.2,-45,-45,-45];hi=[10.3,20.3,7,45,45,45]
        seeds=[list(np.asarray(pos)-center*np.asarray(velocity)-.5*center**2*G)+list(np.asarray(velocity)-center*G)]
    else:
        lo=[center-.11,-.2,-.18,-.05,-45,-45,-45,-45,-45,-45]
        hi=[center+.11,10.2,20.18,7,45,45,45,45,45,45]
        if kind=='floor':
            lo[3]=R-1e-7;hi[3]=R+1e-7;hi[6]=-.1;lo[9]=.1
        elif kind=='net':
            lo[2]=10-R-1e-7;hi[2]=10-R+1e-7;lo[3]=R;hi[3]=.88;lo[5]=.1;hi[8]=.05
        elif kind=='glass':
            lo[2]=R-1e-7;hi[2]=R+1e-7;lo[3]=R;hi[3]=3.;hi[5]=-.1;lo[8]=.1
        seeds=[]
        for t in (center-.06,center,center+.06):
            for frac in (.15,.65):
                v=np.array(velocity,float);after=v.copy()
                if kind=='floor':after[2]=-v[2]*frac
                elif kind in ('net','glass'):after[1]=-v[1]*frac
                else:after*=frac
                seeds.append([t,*pos,*v,*after])
    train=[np.arange(len(t))%4!=0 for t,uv in data];test=[~m for m in train]
    def residual(q,masks):
        return np.concatenate([(project(c,path(t[m],q,kind))-uv[m]).ravel() for c,(t,uv),m in zip(cal,data,masks)])
    best=None
    for s in seeds:
        q=np.clip(s,np.asarray(lo)+1e-9,np.asarray(hi)-1e-9)
        r=least_squares(lambda q:residual(q,train),q,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=200)
        if best is None or r.cost<best.cost:best=r
    q=best.x;tr=residual(q,train);te=residual(q,test)
    rms=lambda r:float(np.sqrt(np.sum(r*r)/(len(r)/2)))
    dense=np.linspace(min(t[0] for t,u in data),max(t[-1] for t,u in data),200);xyz=path(dense,q,kind)
    valid=bool(np.all(xyz[:,2]>=R-.06) and np.all(xyz[:,1]>=-.18) and np.all(xyz[:,1]<=20.18))
    if kind!='free':
        tc=q[0]
        counts=[(int(sum(t<tc)),int(sum(t>tc))) for t,u in data]
        valid=valid and all(min(c)>=4 for c in counts)
    else:counts=None
    return dict(kind=kind,trainRms=rms(tr),testRms=rms(te),physicalWithinWindow=valid,prePostCounts=counts,parameters=q.tolist(),contactXYZ=q[1:4].tolist() if kind!='free' else None,contactRelativeTime=float(q[0]) if kind!='free' else None,confirmed=False)
def main():
    p=argparse.ArgumentParser()
    for k in ('archive','a','b','legacy','joint','output'):p.add_argument(k,type=Path)
    a=p.parse_args();clock=load(a.archive/'source-manifest.json')['clock']
    # Windows nominated by prior diagnostic. No outcomes used in fitting or ranking.
    wins=[(12,195.84,196.30,128256,151889,.16,[6.63,9.97,.45],[2,11,-2]),(36,677.02,677.70,459015,578530,.27,[5.,.04,.65],[1,-7,-3]),(52,1020.70,1021.14,710811,866544,.20,[3.45,9.97,.54],[-2,10,-4])]
    out=[]
    for i,start,end,ia,ib,center,pos,v in wins:
        data=[read_track(f,cam,tid,start,end,clock)[0] for cam,f,tid in [(0,a.a,ia),(1,a.b,ib)]]
        results=[]
        for name,c in [('legacy',load(a.legacy)),('joint',load(a.joint))]:
            for shift in (-.008,0,.008):
                dd=[data[0],(data[1][0]+shift,data[1][1])]
                for k in ('free','floor','net','glass','kink'):
                    r=fit(dd,c,k,center,pos,v);r.update(calibration=name,clockShift=shift)
                    if r['contactRelativeTime'] is not None:r['contactT']=start+r['contactRelativeTime']
                    results.append(r)
        report=dict(id=i,start=start,end=end,samples=[len(t) for t,u in data],fits=results,confirmed=False,scoreEligible=False)
        out.append(report)
        for r in results:
            if r['clockShift']==0:print(i,r['calibration'],r['kind'],round(r['testRms'],3),r['physicalWithinWindow'],r.get('contactT'),r['contactXYZ'],flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
