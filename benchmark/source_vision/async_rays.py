"""Time-compensated triangulation of two actual measured image rays.

The second ray is transported to the first camera's time using a jointly
fitted flight velocity. Output is a model-assisted estimate, never a new
observation, independently verified ball identity or verified contact.
"""
import numpy as np
from stereo import rays
G=np.array([0.,0.,-9.81])

def triangulate(a,b,cal,ta,tb,coef=None,center=None):
    A=cal[0]['C'].copy();B=cal[1]['C'].copy()
    dt=float(tb-ta)
    shift=np.zeros(3)
    if coef is not None:
        if center is None or abs(dt)>.012:return None
        v=np.asarray(coef[3:])+G*(ta-center)
        shift=v*dt+.5*G*dt*dt
        B-=shift
    u=rays(cal[0],[a])[0];v=rays(cal[1],[b])[0]
    M=np.column_stack([u,-v]);sv=np.linalg.svd(M,compute_uv=False)
    if sv[-1]<.02:return None
    depth=np.linalg.lstsq(M,B-A,rcond=None)[0]
    if min(depth)<0:return None
    p=A+depth[0]*u;q=B+depth[1]*v
    sep=float(np.linalg.norm(p-q));xyz=(p+q)/2
    return dict(xyz=xyz.tolist(),sep=sep,clockResidual=dt,rayCondition=float(sv[0]/sv[-1]),transport=shift.tolist(),modelAssisted=coef is not None,confirmed=False)

def audit(h,cal,offset):
    from mono_stereo import trajectory
    out=[]
    for o in h['observations']:
        c=o['source'];ta=o['t'];tb=ta+c['clockResidual']
        raw=triangulate(c['a'],c['b'],cal,ta,tb)
        fixed=triangulate(c['a'],c['b'],cal,ta,tb,np.asarray(h['coef']),h['center'])
        if raw is None or fixed is None:continue
        model=trajectory(np.asarray(h['coef']),ta,h['center'])
        out.append(dict(frame=o['frame'],gopro_frame=c['gopro_frame'],t=ta,raw=raw,compensated=fixed,rawModelDistance=float(np.linalg.norm(np.asarray(raw['xyz'])-model)),compensatedModelDistance=float(np.linalg.norm(np.asarray(fixed['xyz'])-model))))
    return out
