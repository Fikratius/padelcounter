"""Fit a visible floor, end wall, floor sequence in the far PARI crop."""
import numpy as np
from scipy.optimize import least_squares
from .physics import G, R
from .serve_fit import _DRAG, project
from .return_fit import _surface, _q, _arc


def trajectory(params, t):
    # Three unknown contact times. Make the two floor contacts and the
    # reversal at the glass exact; estimate damping from measured pixels.
    x,y,vx,a,b,c,grip,restitution,wall = params
    q1,q2 = _q(b-a),_q(c-b)
    vy = (20-R-y)/q1
    vz = (G*(c-a-q1-q2)/_DRAG + G*q1*q2)/(q1 + (1-_DRAG*q1)*q2)
    point = np.array([x,y,R])
    v = np.array([vx,vy,vz])
    def advance(p,v,dt):
        return _arc(p,v,np.array([dt]))[0],v*np.exp(-_DRAG*dt)-[0,0,G*_q(dt)]
    glass,w = advance(point,v,b-a)
    w *= [1,-wall,1]
    end,u = advance(glass,w,c-b)
    out = _arc(point,v/[grip,grip,-restitution],t-a)
    for begin,p,speed in [(a,point,v),(b,glass,w),(c,end,u*[grip,grip,-restitution])]:
        mask = t>=begin
        out[mask] = _arc(p,speed,t[mask]-begin)
    return out, v


def fit(path):
    if len(path)<24:
        return
    obs = np.array(path)
    ts = obs[:,0]-obs[0,0]
    h = obs[:,2]
    # The ball slows in image elevation before the first bounce. At the
    # end wall its elevation reverses, then it rebounds from the floor.
    for i in range(5,len(path)-16):
        if not (73<h[i]<127 and abs(h[i]-h[i-2])<4 and h[i]-h[i+2]>6):
            continue
        j = i+int(np.argmin(h[i:]))
        if j<i+5 or j>=len(path)-7 or h[i]-h[j]<15:
            continue
        k = j+int(np.argmax(h[j:]))
        if k<j+5 or k>=len(path)-2 or h[k]-h[j]<10 or h[k]-h[k+2]<1:
            continue
        x,y,_ = _surface(obs[i,1:],2,R)[0]
        if not 10<y<19 or not R<x<10-R or np.max(np.diff(ts[:k+3]))>.075:
            continue
        times = ts[[i,j,k]]
        span = slice(0,k+3)
        prior = [.85,.69,.74]
        def residual(params):
            xyz,_ = trajectory(params,ts[span])
            return np.r_[(project(xyz)-obs[span,1:]).ravel(),(params[-3:]-prior)/.10]
        opt = least_squares(residual,[x,y,0,*times,*prior],
                            bounds=([R,10,-16,*(times-.048),.6,.45,.4],
                                    [10-R,19,16,*(times+.048),1,.95,1]),loss='soft_l1')
        xyz,v = trajectory(opt.x,ts[span])
        err = np.linalg.norm(project(xyz)-obs[span,1:],axis=1)
        if (np.max(err)>4.5 or np.mean(err)>1.4 or not 4<v[1]<27 or
                np.any(xyz<[R,R,R-.001]) or np.any(xyz>[10-R,20-R,7]) or
                xyz[0,1]>9.7 or np.min(xyz[np.abs(xyz[:,1]-10)<.5,2],initial=8)<.92):
            continue
        return obs[span,0],xyz


def rebounds(tracks, frames, extend):
    times = sorted(frames)
    for tr in tracks:
        if (len(tr)<5 or tr[0][2]<145 or tr[0][2]-tr[4][2]<25 or
                tr[4][2]>173 or np.mean([p[3] for p in tr[:5]])>121):
            continue
        path = extend([p[:3] for p in tr[:5]],frames,times)
        result = fit(path)
        if result is not None:
            yield result
