"""Calibrated source-ray sensitivity. Advisory, not a sensor certificate.
Propagates local image-coordinate covariance and an explicit time uncertainty.
No claim of true calibrated confidence unless noise parameters are measured.
"""
import numpy as np
from async_rays import triangulate

def estimate(a,b,cal,ta,tb,*,sigma_a=.5,sigma_b=.5,sigma_t=.002,coef=None,center=None):
    if min(sigma_a,sigma_b,sigma_t)<0:raise ValueError('negative uncertainty')
    xy=np.asarray([*a,*b],float)
    def f(q,time):
        x=triangulate(q[:2],q[2:],cal,ta,time,coef,center)
        return None if x is None else np.asarray(x['xyz'])
    nominal=f(xy,tb)
    if nominal is None:return None
    cols=[]
    for i in range(4):
        d=np.zeros(4);d[i]=.25
        p,m=f(xy+d,tb),f(xy-d,tb)
        if p is None or m is None:return None
        cols.append((p-m)/.5)
    # A clock error affects triangulation even with an uncompensated nominal
    # estimate: move ray origin according to a proposed velocity, if known.
    # Otherwise clock variance is unknown, not zero.
    time_known=coef is not None
    if time_known:
        e=.0001
        p,m=f(xy,tb+e),f(xy,tb-e)
        if p is None or m is None:return None
        cols.append((p-m)/(2*e))
    J=np.column_stack(cols)
    sigmas=[sigma_a,sigma_a,sigma_b,sigma_b]+([sigma_t] if time_known else [])
    C=(J*np.square(sigmas))@J.T
    eigen=np.maximum(0,np.linalg.eigvalsh(C))
    return dict(covariance=C.tolist(),axisSigma=np.sqrt(np.maximum(0,np.diag(C))).tolist(),
        maxSigma=float(np.sqrt(eigen[-1])),assumedPixelSigma=[sigma_a,sigma_b],
        assumedClockSigma=sigma_t if time_known else None,clockUncertaintyIncluded=time_known,
        certified=False)
