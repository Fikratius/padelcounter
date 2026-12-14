"""Joint static-court fit with a triangulation consistency penalty.
Training landmarks only. Approximate manually selected landmarks,
not surveyed court coordinates or independent verification.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from court_recalibration_ab import W,S,T,held,ambiguous,evaluate
from source_recalibration import pack,unpack
from surface_pixel_audit import project
from stereo import load,rays

def batch_triangulation(cal,uv):
    a,b=cal
    u,v=rays(a,uv[0]),rays(b,uv[1])
    d=np.sum(u*v,axis=1)
    w=a['C']-b['C'];du=u@w;dv=v@w
    den=np.maximum(1-d*d,1e-8)
    s=(d*dv-du)/den;t=(dv-d*du)/den
    return (a['C']+s[:,None]*u+b['C']+t[:,None]*v)/2

def fit(cams,sigma):
    mask=~held&~ambiguous
    start=np.concatenate([pack(c)[:9] for c in cams])
    def unpack_pair(x):return [unpack(np.r_[x[:9],0,0]),unpack(np.r_[x[9:],0,0])]
    def residual(x):
        cs=unpack_pair(x)
        pix=[((project(c,W[mask])-S[i][mask])/T[mask,None]).ravel() for i,c in enumerate(cs)]
        xyz=batch_triangulation(cs,[s[mask] for s in S])
        prior=np.r_[(cs[0]['C'][2]-6)/.75,(cs[1]['C'][2]-7.5)/.75,(x[7]-750)/40,(x[8]-405)/40,(x[16]-750)/40,(x[17]-500)/40]
        return np.r_[*pix,((xyz-W[mask])/sigma).ravel(),prior]
    lo=np.full(18,-np.inf);hi=np.full(18,np.inf)
    for k in (0,9):lo[k+6]=500;hi[k+6]=3000;lo[k+7]=500;hi[k+7]=1000;lo[k+8]=200;hi[k+8]=800
    r=least_squares(residual,start,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=700)
    return unpack_pair(r.x)

def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    cams=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.base)]
    result={'independent':evaluate(cams)}
    a.out.mkdir(parents=True,exist_ok=True)
    for sigma in (.1,.2,.4):
        cs=fit(cams,sigma);k='joint_'+str(sigma)
        result[k]=evaluate(cs)
        (a.out/(k+'.json')).write_text(json.dumps([{k:v.tolist() for k,v in c.items()} for c in cs],indent=2))
    (a.out/'joint-ab.json').write_text(json.dumps(dict(results=result,certified=False),indent=2))
    for k,r in result.items():
        print(k,'held RMS',[round(c['holdout']['rms'],2) for c in r['cameras']],'stereo RMS',round(r['stereoError']['rms'],3),'vertical RMS',round(r['verticalError']['rms'],3))
        print([(p['name'],round(p['error'],3),round(p['zError'],3)) for p in r['stereo']])
if __name__=='__main__':main()
