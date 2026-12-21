"""Offline fit of flights leaving and reentering the lower PARI image.

Compare both possible floor/end-glass orders. Unknown gap interiors stay
absent from rendered samples. Never export contact hypotheses to the scorer.
"""
import numpy as np
from scipy.optimize import least_squares
from .physics import G, R
from .serve_fit import project, _DRAG


def motion(point, v, t):
    t = np.asarray(t, dtype=float)
    q = -np.expm1(-_DRAG*t)/_DRAG
    p = point + q[..., None]*v
    p[..., 2] -= G*(t-q)/_DRAG
    return p


def velocity(v,t):
    q = -np.expm1(-_DRAG*t)/_DRAG
    return v*(1-_DRAG*q)-np.array([0.,0.,G*q])


def branch(params, wall_first, times):
    # First contact at t0. Constrain the other axis to reach its own
    # surface after dt. Integrate both measured arcs from those anchors.
    x,vx,vy,vz,t0,dt,glass,bounce,slip,grip = params
    v = np.array([vx,vy,vz])
    wall = np.array([slip,-glass,slip])
    floor = np.array([grip,grip,-bounce])
    first, second = (wall,floor) if wall_first else (floor,wall)
    next_axis = 2 if wall_first else 1
    a = np.array([x,R,R])
    a[next_axis] += R-motion(a,v*first,dt)[next_axis]
    b = motion(a,v*first,dt)
    w = velocity(v*first,dt)*second
    xyz = motion(a,v,times-t0)
    mid = times>=t0
    xyz[mid] = motion(a,v*first,times[mid]-t0)
    post = times>=t0+dt
    xyz[post] = motion(b,w,times[post]-t0-dt)
    return xyz,a,b


def solve(pre,post,wall_first):
    obs = np.array([p[:3] for p in pre+post])
    origin = pre[-1][0]
    t = obs[:,0]-origin
    gap = post[0][0]-origin
    def objective(x):
        xyz,a,b = branch(x,wall_first,t)
        error = project(xyz)-obs[:,1:]
        prior = (x[6:]-[.73,.71,.9,.86])/[.1,.07,.07,.08]
        return np.r_[error.ravel()/1.6, prior, max(0,x[4]+x[5]-gap-.04)*100]
    init = [5+(pre[-1][1]-465)/115,0,-12,-4,gap*.3,gap*.4,.73,.71,.9,.86]
    low = [.05,-21,-40,-24,-.05,0,.49,.5,.65,.6]
    high = [9.95,21,-4,-.01,gap,.45,.95,.9,1.,1.]
    result = least_squares(objective,np.clip(init,low,high),bounds=(low,high),
                           loss='soft_l1',max_nfev=100)
    xyz,a,b = branch(result.x,wall_first,t)
    residual = np.linalg.norm(project(xyz)-obs[:,1:],axis=1)
    return dict(order='wall_first' if wall_first else 'floor_first',
                error=float(np.sqrt(np.mean(residual**2))),cost=float(result.cost),
                params=result.x.tolist(),contacts=[a.tolist(),b.tolist()],xyz=xyz)


def pairs(tracks):
    def usable(tr):
        return len(tr)>=6 and np.mean([p[3] for p in tr])<118
    for incoming in tracks:
        if not usable(incoming) or incoming[-1][2]<330:
            continue
        pre = [p for p in incoming if incoming[-1][0]-p[0]<=.46]
        if (len(pre)<7 or pre[-1][2]-pre[0][2]<230 or
            min(np.diff([p[2] for p in pre]))<3):
            continue
        for outgoing in tracks:
            if not usable(outgoing) or not .07 < outgoing[0][0]-pre[-1][0]<.46:
                continue
            post = [p for p in outgoing if p[0]-outgoing[0][0]<=.34]
            if (len(post)<7 or post[0][2]<450 or post[0][2]-post[-1][2]<125 or
                max(np.diff([p[2] for p in post]))>0):
                continue
            yield pre,post


def refine(scene, tracks, protected=()):
    """Keep only well separated models supported on both visible branches."""
    rows = [list(row) for row in scene['positions']]
    index = {t: i for i,(t,_) in enumerate(rows)}
    log = []
    blocked = list(protected)
    for pre,post in pairs(tracks):
        start,end = pre[0][0],post[-1][0]
        if any(start<=b and end>=a for a,b in blocked):
            continue
        indices = [index[p[0]] for p in pre+post]
        if any(not 0 < b[0]-a[0] <= .074 for arc in (pre, post)
               for a,b in zip(arc,arc[1:])):
            continue
        best,alt = sorted((solve(pre,post,w) for w in (True,False)),key=lambda a:a['cost'])
        xyz = best.pop('xyz')
        # If both orders put the collision at the corner, the data do
        # not distinguish them. Do not select by which team would win.
        if (best['error']>2 or alt['cost']-best['cost']<6 or best['params'][5]<.025
                or not np.isfinite(xyz).all() or np.any(xyz<[R,R,R-.001])
                or np.any(xyz>[10-R,10-R,8])):
            continue
        for i,p in zip(indices,xyz):
            rows[i][1] = p.tolist()
        # Keep the hole even if a stale reconstruction placed another
        # object in it. The two surfaces are fit constraints only.
        for i in range(indices[len(pre)-1]+1, indices[len(pre)]):
            rows[i][1] = None
        for i,step in ((indices[0],-1),(indices[-1],1)):
            j = i+step
            while 0<=j<len(rows) and abs(rows[i][0]-rows[j][0])<.15:
                t,p = rows[j]
                if any(a<=t<=b for a,b in blocked):
                    break
                if p is not None:
                    if np.linalg.norm(np.subtract(p,rows[i][1]))<=45*abs(rows[i][0]-t):
                        break
                    rows[j][1] = None
                j += step
        blocked.append((start,end))
        log.append(dict(start=start,end=end,missing=[pre[-1][0],post[0][0]],
                        samples=len(indices),otherCost=alt['cost'],**best))
    return dict(scene,positions=rows),log
