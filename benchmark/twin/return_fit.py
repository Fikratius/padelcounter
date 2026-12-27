"""Offline optical recovery of rebounds and returns from a masked end view.

All contact surfaces are hypotheses, never point labels. Require a resolved
change of motion and short reprojection residuals on both sides. No samples
outside observed spans, guesses from score, or completions past occlusions.
"""
import numpy as np
from benchmark.source_vision.plai_visual import require_court_mask
from .physics import G, R
from .serve_fit import _CENTER, _DRAG, _planes, project


def _ray(uv):
    planes = _planes(np.atleast_2d(uv))
    d = np.cross(planes[:, 0], planes[:, 1])
    return d/d[:, 1:2]


def _surface(uv, axis, value):
    d = _ray(uv)
    return _CENTER + d*((value-_CENTER[axis])/d[:, axis:axis+1])


def _q(t):
    return -np.expm1(-_DRAG*t)/_DRAG


def _arc(p, velocity, t):
    scale = _q(t)
    return p + scale[:, None]*velocity - ((t-scale)*G/_DRAG)[:, None]*[0, 0, 1]


def _rear_pairs(ts, rear):
    # Enumerate plausible floor-to-floor arcs at the back. A bright shoe can
    # move across this region too. Check forward and backward direction
    # changes, physical curvature, and support in the middle independently.
    rows = [np.array([[u/2, v/2] for u,v,d,n in cs if 4<=n<=64 and d>=48 and v>=105],
                     float).reshape(-1, 2) for _,cs in rear]
    width = max(map(len, rows), default=0)
    if not width:
        return
    pixels = np.full((len(ts), width, 2), 1e4)
    for i, row in enumerate(rows):
        pixels[i,:len(row)] = row
    ends = {}
    for i in range(3,len(ts)-3):
        for u,v,d,n in rear[i][1]:
            if v<130 or not 11<=n<=38 or d<60:
                continue
            uv=np.array([u/2,v/2])
            def up(j):
                d = pixels[j]-uv
                return ((d[:, 1] < -.5) & (np.abs(d[:, 0])<9)).any()
            if up(i-3) and up(i+3) and any(
                    abs(x-u)<9 and abs(y-v)<9 and k>=105 and 10<=m<=36
                    for x,y,k,m in rear[i-1][1]):
                ends.setdefault(i,[]).append((_surface(uv,2,R)[0],uv))
    best = []
    for i, entry in ends.items():
        for j in range(i+10,i+31):
            if j not in ends:
                continue
            t = ts[i:j+1]-ts[i]
            q = _q(t[-1])
            for a,u in entry:
                for b,v in ends[j]:
                    if not (abs(u[0]-v[0])>4 and abs(u[1]-v[1])>2):
                        continue
                    velocity = (b-a)/q
                    velocity[2] += G*(t[-1]-q)/(_DRAG*q)
                    if (np.linalg.norm(velocity[:2])>11 or np.linalg.norm(u-v)<5 or
                            min(a[1],b[1]) < 10+R or max(a[1],b[1])>20-R or
                            min(a[0],b[0])<R or max(a[0],b[0])>10-R):
                        continue
                    xyz = _arc(a,velocity,t)
                    uv = project(xyz)
                    err = np.linalg.norm(pixels[i:j+1]-uv[:,None],axis=-1).min(1)
                    if np.mean(err<1.8)<.8 or np.median(err)>1.3 or np.max(err)>3.2:
                        continue
                    # Demand the measured approach and departure, too.
                    before = _arc(a,velocity*[1.1,1.1,-1.45],ts[i-3:i]-ts[i])
                    arrival = velocity*(1-_DRAG*q)-[0,0,G*q]
                    after = _arc(b,arrival*[.9,.9,-.69],ts[j+1:j+4]-ts[j])
                    e = np.linalg.norm(np.vstack([pixels[i-3:i],pixels[j+1:j+4]])-
                                       project(np.vstack([before,after]))[:,None],axis=-1).min(1)
                    if (np.sum(e[:3]<4)<2 or np.sum(e[3:]<3)<2 or
                            np.mean(e.clip(max=8))>2.7):
                        continue
                    merit = len(t)-np.mean(err)*2-np.mean(e.clip(max=8))
                    best.append((merit,i-3,j+4,np.vstack([before,xyz,after])))
    for _,i,j,xyz in sorted(best, key=lambda a:-a[0]):
        yield i,j,xyz,'rear_floor_pair'


def _anchored(uv,dt,contact,prior):
    # With a contact fixing the scale, the remaining unknowns are the three
    # Cartesian velocities. Linear drag gives a linear least squares problem.
    planes=_planes(uv)
    q=_q(dt)
    design=(planes*q[:,None,None]).reshape(-1,3)
    rhs=np.sum(planes*(_CENTER-contact+((dt-q)*G/_DRAG)[:,None]*[0,0,1])[:,None],2).ravel()
    weight=np.array([.008,.006,.008])
    velocity=np.linalg.lstsq(np.vstack([design,np.diag(weight)]),
                             np.r_[rhs,weight*prior],rcond=None)[0]
    return velocity,_arc(contact,velocity,dt)


def _net_returns(ts,rows):
    # Detect a rapid descending approach followed by a much slower drop
    # on the tape plane. A terminal disappearance does not suffice.
    peaks=[np.array([[x,y] for x,y,n,u,k,_ in cs if 4<=n<=28 and k>=45
                     and u<=131 and y<=151]).reshape(-1,2) for *_,cs in rows]
    for i in range(10,len(ts)-14):
        for uv in peaks[i]:
            if not 118<=uv[1]<=134:
                continue
            contact=_surface(uv,1,10+R)[0]
            if not R<contact[0]<10-R or not .18<contact[2]<.88:
                continue
            good=[]
            for j in range(i+6,i+14):
                for b in peaks[j]:
                    if not (abs(b[0]-uv[0])<13 and 142<=b[1]<=149):
                        continue
                    floor=_surface(b,2,R)[0]
                    if abs(floor[1]-10-R)>.2:
                        continue
                    floor[1]=max(floor[1],10+R)
                    dt=ts[i:j+1]-ts[i]
                    q=_q(dt[-1])
                    velocity=(floor-contact)/q
                    velocity[2]+=G*(dt[-1]-q)/(_DRAG*q)
                    if velocity[2]>.5:
                        continue
                    tail=_arc(contact,velocity,dt)
                    errs=[min([np.linalg.norm(r-p) for r in peaks[k]]+[10])
                          for k,p in enumerate(project(tail),i)]
                    if np.mean(errs)<1.9 and np.mean(np.array(errs)<2.8)>.85:
                        good.append((np.mean(errs),j,tail))
            if not good:
                continue
            _,j,tail=min(good,key=lambda item:item[0])
            # An apparent drop can come from several unrelated trajectories.
            # Require coherent supported flight into the turn.
            for a in peaks[i-2]:
                if not 11<uv[1]-a[1]<29 or abs(a[0]-uv[0])>24:
                    continue
                support=[i-2,i]
                obs=[a,uv]
                for k in range(i-3,i-11,-1):
                    if not len(peaks[k]):
                        continue
                    step=(ts[k]-ts[support[0]])/(ts[support[1]]-ts[support[0]])
                    p=obs[0]+step*(obs[1]-obs[0])
                    errs=np.linalg.norm(peaks[k]-p,axis=1)
                    if errs.min()<3:
                        support.insert(0,k)
                        obs.insert(0,peaks[k][errs.argmin()])
                if len(obs)<7 or support[0]>i-7:
                    continue
                offset=np.array(support)-support[0]
                times=ts[support[0]:i+1]-ts[i]
                v,xyz=_anchored(np.array(obs),times[offset],contact,[0,-11,-4])
                if (-30<v[1]<-4 and -16<v[2]<0 and np.linalg.norm(v)<40 and
                        np.max(np.linalg.norm(project(xyz)-obs,axis=1))<2.5):
                    yield support[0],j+1,np.vstack([_arc(contact,v,times[:-1]),tail]),'approach_drop'


def _near_returns(ts,tracks,rows):
    # A masked sideline can clip the actual rebound. Fit the intersection of
    # supported approach and departure arcs in a small sub-frame search.
    peaks=[np.array([[x,y] for x,y,n,u,k,_ in cs if 5<=n<=70 and k>=54
                     and u<=124 and y>=120]).reshape(-1,2) for *_,cs in rows]
    for track in tracks:
        tr=np.asarray(track,float)
        if (len(tr)<8 or tr.shape[1]<5 or not 150<tr[-1,2]<375 or
                tr[:,3].mean()>122 or tr[:,4].mean()<67 or
                tr[-1,2]-tr[:,2].min()<75 or tr[:,2].min()>139):
            continue
        choices=[]
        for delta in np.arange(-.095,.071,.004):
            hit=tr[-1,0]+delta
            part=tr[(tr[:,0]>hit-.385)&(tr[:,0]<=hit)]
            if (len(part)<7 or hit-part[0,0]<.23 or hit-part[-1,0]>.085 or
                    np.diff(part[:,0]).max()>.105 or part[-1,2]-part[0,2]<50):
                continue
            dt=part[:,0]-hit
            uv=np.polyfit(dt,part[:,1:3],2)[-1]
            axis=2
            point=_surface(uv,2,R)[0]
            if not R<=point[0]<=10-R:
                axis=0
                point=_surface(uv,0,R if point[0]<R else 10-R)[0]
            if not R<=point[1]<10 or not R-.001<=point[2]<=3:
                continue
            v,xyz=_anchored(part[:,1:3],dt,point,[0,-11,-5])
            err=np.linalg.norm(project(xyz)-part[:,1:3],axis=1)
            if (max(err)>2.6 or not -28<v[1]<-2 or v[2]>-1 or
                    np.linalg.norm(v)>37 or (axis==0 and v[0]*(point[0]-5)<4)):
                continue
            # Propose and then refit the departure, allowing energy loss.
            prior=v*([-.6,.5,.5] if axis==0 else [.72,.66,-.74])
            k=np.searchsorted(ts,hit)
            post=ts[k:k+8]-hit
            expected=project(_arc(point,prior,post))
            obs=[]
            for j,p in enumerate(expected,k):
                if not len(peaks[j]):
                    continue
                dist=np.linalg.norm(peaks[j]-p,axis=1)
                if min(dist)<5+130*(ts[j]-hit):
                    obs.append((j,peaks[j][dist.argmin()]))
            minimum=4 if axis==0 else 3
            if len(obs)<minimum:
                continue
            for n in range(len(obs),minimum-1,-1):
                ids=np.array([i for i,p in obs[:n]])
                if ids[0]>k+1 or max(np.diff(ids))>2 or ts[ids[-1]]-hit<.06:
                    continue
                measured=np.array([p for i,p in obs[:n]])
                v2,tail=_anchored(measured,ts[ids]-hit,point,prior)
                residual=np.linalg.norm(project(tail)-measured,axis=1)
                if (max(residual)>2.35 or np.linalg.norm(v2)>np.linalg.norm(v)*1.05
                        or not .23<-v2[axis]/v[axis]<1.05 or v2[1]>1.
                        or np.any(tail[:,2]<R-.001) or
                        (axis==0 and np.abs(measured[0,0]-measured[-1,0])<15)):
                    continue
                a=np.searchsorted(ts,part[0,0])
                b=ids[-1]+1
                path=np.vstack([_arc(point,v,ts[a:k]-hit),_arc(point,v2,ts[k:b]-hit)])
                if (np.any(path<[R-.001,R-.001,R-.001]) or
                    np.any(path>[10-R+.001,20-R+.001,8]) or
                    np.any((np.abs(path[:,1]-10)<.2)&(path[:,2]<.9))):
                    continue
                cost=err.mean()+residual.mean()+.12*np.linalg.norm(v2-prior)-.17*n
                # Extend a fitted approach only over existing observations.
                # A valid image detection can have had the wrong depth in
                # the older, unanchored reconstruction.
                for t,u,w,*_ in reversed(tr[tr[:,0]<part[0,0]]):
                    if ts[a]-t>.105:
                        break
                    m=np.searchsorted(ts,t)
                    extra=_arc(point,v,ts[m:a]-hit)
                    if (len(extra)==0 or np.linalg.norm(project(extra[0])-[u,w])>3 or
                            np.any(extra<[R,R,R]) or np.any(extra>[10-R,20-R,8]) or
                            np.any((np.abs(extra[:,1]-10)<.2)&(extra[:,2]<.9))):
                        break
                    path=np.vstack([extra,path])
                    a=m
                choices.append((cost,a,b,path,'side_turn' if axis==0 else 'court_turn'))
        if choices:
            yield min(choices,key=lambda c:c[0])[1:]


def refine(scene,tracks,people,*,raw=None,protected=()):
    """Return a new scene and diagnostics. World y increases away from source."""
    ts = np.array([t for t,_ in scene['positions']])
    if not np.all(np.diff(ts)>0):
        raise ValueError('unsorted timestamps')
    blocked = np.zeros(len(ts),bool)
    for start,end in protected:
        blocked |= (ts>=start)&(ts<=end)
    rows = [list(row) for row in scene['positions']]
    log = []
    def add(items):
        for i,j,xyz,kind in items:
            if (blocked[i:j].any() or not np.isfinite(xyz).all() or
                    np.any(xyz < [R-.001,R-.001,R-.001]) or
                    np.any(xyz > [10-R+.001,20-R+.001,8])):
                continue
            log.append(dict(kind=kind,start=float(ts[i]),end=float(ts[j-1]),count=int(j-i),
                            added=sum(r[1] is None for r in rows[i:j])))
            blocked[i:j] = True
            for k, point in enumerate(xyz,i):
                rows[k][1] = point.tolist()
    if raw is not None:
        require_court_mask(raw)
        if (raw.get('featureWidth')!=960 or
                not np.array_equal([t for t,_ in raw['rear']],ts) or
                not np.array_equal([r[0] for r in raw['rows']],ts)):
            raise ValueError('wrong source calibration, mask or timestamps')
        add(_rear_pairs(ts,raw['rear']))
        add(_net_returns(ts,raw['rows']))
        add(_near_returns(ts,tracks,raw['rows']))
        from .net_recovery import recover_arcs
        add(recover_arcs(ts, tracks))
    # Do not let an old, incompatible depth hypothesis create a teleport
    # at a refitted boundary. Never touch another fit or a protected serve.
    for event in log:
        event['removed']=0
        for label,sign in [('start',-1),('end',1)]:
            i=np.searchsorted(ts,event[label])
            j=i+sign
            while 0<=j<len(ts) and abs(ts[j]-ts[i])<.15 and not blocked[j]:
                if rows[j][1] is not None:
                    speed=np.linalg.norm(np.subtract(rows[j][1],rows[i][1]))/abs(ts[j]-ts[i])
                    if speed<=45:
                        break
                    rows[j][1]=None
                    event['removed']+=1
                j+=sign
    return dict(scene,positions=rows),log
