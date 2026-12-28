"""Additional metric tail hypotheses for the offline 30 Hz PLAI 219 renderer.

Constraining a rebound to the floor and sharing horizontal velocity through impact
allows a shorter arc on the outgoing side than an unconstrained 3-D refit.
Do not give any scene fields or candidate contact times to the four-lens judge.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .plai_flash_scene import Camera, POSE, physical, compatible, project
from .plai_scene_extend import measurements, check_rays, accept


def rebound(cam, t, uv, retain=.83):
    """Joint constrained perspective solve, arbitrary vertical restitution."""
    if min(sum(t<-.004),sum(t>.004)) < 3:
        return
    r = cam.rotation
    a = r[None,:2] - uv[:,:,None]*r[None,2:3]
    left, right = np.minimum(t,0), np.maximum(t,0)
    h = left + retain*right
    gravity = .035 - 4.905*t*t
    b = a@cam.center - a[:,:,2]*gravity[:,None]
    design = np.concatenate((a[:,:,:2], a[:,:,:2]*h[:,None,None],
                             a[:,:,2:]*left[:,None,None], a[:,:,2:]*right[:,None,None]),axis=2)
    mat = design.reshape(-1,6)
    state, _, rank, _ = np.linalg.lstsq(mat, b.ravel(),rcond=None)
    x,y,vx,vy,u,v = state
    if (rank != 6 or not .25 < math.hypot(vx,vy) < 33 or
            not -18 < u < -.7 or not .32 < -v/u < .99):
        return
    xyz = np.column_stack((x+h*vx, y+h*vy, gravity+u*left+v*right))
    if not physical(np.insert(xyz, np.searchsorted(t,0), [x,y,.035],axis=0)):
        return
    q = (xyz-cam.center)@r.T
    z = q[:,2]
    if min(z)<1 or max(z)>24:
        return
    err = cam.f*np.linalg.norm(q[:,:2]/z[:,None]-uv,axis=1)
    rms = np.sqrt(np.mean(err**2))
    if rms>1.6 or err.max()>3.5:
        return
    points = cam.center + (np.c_[uv,np.ones(len(t))]*z[:,None])@r
    if not physical(points):
        return
    # Sensitivity to centre errors with fixed contact time and retention.
    inv = np.linalg.pinv((design/z[:,None,None]).reshape(-1,6))
    dz = (r[2,:2]@inv[:2] + h[:,None]*(r[2,:2]@inv[2:4])
          + r[2,2]*(left[:,None]*inv[4]+right[:,None]*inv[5]))
    sigma = max(.65,rms)/cam.f * np.linalg.norm(dz,axis=1)
    if sigma.max() > .85 or (sigma/z).max() > .13:
        return
    return points, float(rms+sigma.max())


def floors(cam, ts, px, uv, old, cues):
    frames = np.flatnonzero(np.isfinite(px[:,0]))
    choices = {}
    for e in cues:
        f, support = e['frame'], e['supportFrames']
        if (type(f) is not int or not 0 <= f < len(ts) or
                e.get('scoreEligible') is not False or
                e.get('provenance') != 'source_floor_candidate' or
                not abs(e['t']*30-f) <= .51 or not support or support != sorted(set(support))
                or any(type(i) is not int or not 0 <= i < len(ts) or abs(i-f)>8 or
                       not np.isfinite(px[i,0]) for i in support)):
            raise ValueError('Unsupported impact')
        tau = np.interp(e['t']*30, support, ts[support])
        for radius in (11,8,6,5):
            lo,hi = np.searchsorted(frames, [f-radius,f+radius+1])
            ids = frames[lo:hi]
            if (len(ids)<max(8,radius) or np.max(np.diff(ids))>3 or
                    np.isfinite(old[ids,0]).all()):
                continue
            proposals = []
            for delta in (0.,-.012,.012,-.024,.024,-.036,.036):
                a = rebound(cam, ts[ids]-tau-delta, uv[ids])
                if a is None:
                    continue
                points, err = a
                if np.any(np.linalg.norm(points-old[ids],axis=1)>.32):
                    continue
                proposals.append((points,err+3*abs(delta)))
            if not proposals:
                continue
            points, error = min(proposals,key=lambda p:p[1])
            # Other plausible timings must not imply a different arc.
            if any(np.max(np.linalg.norm(q-points,axis=1))>.48
                   for q,score in proposals if score < error+.45):
                continue
            for i,q in zip(ids,points):
                if not np.isfinite(old[i,0]):
                    choices.setdefault(i,[]).append((q,error))
            break
    return {i:min(opts,key=lambda q:q[1])[0] for i,opts in choices.items()
            if all(math.dist(q,opts[0][0])<.4 for q,_ in opts)}


def continuation(cam, p, times, uv, history):
    """Use ray curvature and a known start position to refit outgoing velocity.

    Use the recent history as a weak prior. Reject any large unexplained
    change of motion at the join. Both temporal directions are supported.
    """
    r = cam.rotation
    a = r[None,:2] - uv[:,:,None]*r[None,2:3]
    origin = np.tile(p-cam.center,(len(times),1))
    origin[:,2] -= 4.905*times**2
    b = -np.einsum('ijk,ik->ij',a,origin)
    design = a*times[:,None,None]
    z = np.full(len(times), (p-cam.center)@r[2])
    if min(z)<1:
        return
    for _ in range(2):
        # One m/s change in speed is plausible at this time scale.
        mat = np.vstack(((design/z[:,None,None]).reshape(-1,3), np.eye(3)/cam.f))
        target = np.r_[(b/z[:,None]).ravel(), history/cam.f]
        v = np.linalg.lstsq(mat,target,rcond=None)[0]
        q = (origin+v*times[:,None])@r.T
        z = q[:,2]
        if min(z)<1 or max(z)>24:
            return
    if np.linalg.norm(v-history)>3.75 or np.linalg.norm(v)>36:
        return
    err = cam.f*np.linalg.norm(q[:,:2]/z[:,None]-uv,axis=1)
    rms = np.sqrt(np.mean(err**2))
    if rms > 1.65 or max(err)>3.8:
        return
    sigma = max(.75,rms)/cam.f*np.linalg.norm(r[2]@np.linalg.pinv(mat))*abs(times[-1])
    if sigma > .6 or sigma/z[-1]>.10:
        return
    path = cam.center+(np.c_[uv,np.ones(len(z))]*z[:,None])@r
    if not physical(np.vstack((p,path))):
        return
    return path, rms+sigma


def ends(cam, ts, px, uv, old):
    observed = np.isfinite(px[:,0])
    known = np.isfinite(old[:,0])
    anchors = np.flatnonzero(known)
    choices = {}
    for step in (1,-1):
        for pos,i in enumerate(anchors):
            if 0<=i+step<len(ts) and known[i+step]:
                continue
            history = pos-step*np.arange(1,6)
            history = anchors[history[(history>=0)&(history<len(anchors))]]
            stops = np.flatnonzero(abs(np.diff(np.r_[i,history]))>2)
            if len(stops):
                history = history[:stops[0]]
            if len(history)<2:
                continue
            dt = ts[history]-ts[i]
            before = old[history]-old[i]
            before[:,2] += 4.905*dt**2
            velocity = (dt@before)/(dt@dt)
            if not .65<np.linalg.norm(velocity)<36:
                continue
            if np.max(np.linalg.norm(before-dt[:,None]*velocity,axis=1)) > .12:
                continue
            ids = i+step*np.arange(1,18)
            ids = ids[(ids>=0)&(ids<len(ts))]
            stops = np.flatnonzero(known[ids])
            if len(stops):
                ids = ids[:stops[0]]
            ids = ids[observed[ids]]
            stops = np.flatnonzero(abs(np.diff(np.r_[i,ids]))>3)
            if len(stops):
                ids = ids[:stops[0]]
            for n in range(len(ids),0,-1):
                use = ids[:n]
                answer = continuation(cam,old[i],ts[use]-ts[i],uv[use],velocity)
                if answer is None:
                    continue
                points,err = answer
                for j,p in zip(use,points):
                    choices.setdefault(j,[]).append((p,err+abs(ts[i]-ts[j])))
                break
    return {i:min(opts,key=lambda q:q[1])[0] for i,opts in choices.items()
            if math.dist(opts[-1][0],opts[0][0])<.4}


def bridge(cam, ts, px, uv, old):
    """Short, bracketed gaps only. Check velocities on both sides.

    Never use an extrapolated point as an interpolation endpoint outside
    the measured support. A gap containing an unexplained turn stays empty.
    """
    known = np.flatnonzero(np.isfinite(old[:,0]))
    result = {}
    for a,i,j,b in zip(known,known[1:],known[2:],known[3:]):
        if not 2 <= j-i <= 9 or max(i-a,b-j)>2 or ts[j]-ts[i]>.31:
            continue
        dt = ts[j]-ts[i]
        index = np.arange(i+1,j)
        observed = np.isfinite(px[index,0])
        if np.diff(np.r_[i,index[observed],j]).max()>4:
            continue
        u = (old[i]-old[a])/(ts[i]-ts[a])
        v = (old[b]-old[j])/(ts[b]-ts[j])
        u[2] -= 4.905*(ts[i]-ts[a])
        v[2] += 4.905*(ts[b]-ts[j])
        h = ts[index]-ts[i]
        rate = (old[j]-old[i])/dt
        rate[2] += 4.905*dt
        model = old[i]+h[:,None]*rate
        model[:,2] -= 4.905*h*h
        if (np.linalg.norm(rate)>35 or np.linalg.norm(rate-u)>3.5 or
                np.linalg.norm(rate-[0,0,9.81*dt]-v)>3.5):
            continue
        if not physical(np.vstack((old[i],model,old[j]))):
            continue
        ids = index[observed]
        if len(ids):
            q = model[observed]
            if np.max(np.linalg.norm(project(cam,q)-px[ids],axis=1))>3.3:
                continue
            z = (q-cam.center)@cam.rotation[2]
            model[observed] = cam.center+(np.c_[uv[ids],np.ones(len(ids))]*z[:,None])@cam.rotation
        if physical(np.vstack((old[i],model,old[j]))):
            result.update(zip(index,model))
    return result


def reconstruct(ts, px, old, cues, camera):
    valid = np.isfinite(px[:,0])
    uv = camera.rays(px)
    xyz = old.copy()
    labels = {}
    for tag, method in (
            ('rebound', lambda: floors(camera,ts,px,uv,xyz,cues)),
            ('continuation', lambda: ends(camera,ts,px,uv,xyz)),
            ('bridge', lambda: bridge(camera,ts,px,uv,xyz))):
        for i,p in accept(ts,xyz,method()).items():
            xyz[i] = p
            labels[i] = tag if valid[i] else 'interpolated'
    return xyz,labels


def inputs(scene, tracks):
    tags = scene.get('provenance', [])
    if 'renderedPositions' in scene['coverage'] or len(tags) != len(scene['positions']) or any(
            (p is None) != (tag is None) or tag not in {None,'original','edge','floor','flight'}
            for tag,(_,p) in zip(tags,scene['positions'])):
        raise ValueError('Expected a first-pass, measurement-only expanded scene')
    cam = Camera(POSE)
    src = dict(scene, coverage={})
    del src['provenance']
    ts,old,px = measurements(src,tracks,cam)
    return cam,ts,old,px


def extend(scene, tracks, cues):
    cam,ts,old,px = inputs(scene,tracks)
    xyz,labels = reconstruct(ts,px,old,cues,cam)
    observed = np.isfinite(px[:,0])
    residual = check_rays(cam,xyz[observed],px[observed])
    provenance = list(scene['provenance'])
    for i,tag in labels.items():
        provenance[i] = tag
    ids = np.flatnonzero(np.isfinite(xyz[:,0]))
    if any(not compatible(xyz[i],xyz[j],ts[j]-ts[i])
           for i,j in zip(ids,ids[1:]) if ts[j]-ts[i]<.15):
        raise ValueError('Inconsistent tail join')
    n = provenance.count('interpolated')
    coverage = dict(scene['coverage'], sourcePositions=len(ids)-n, renderedPositions=len(ids),
                    reboundPositions=provenance.count('rebound'),
                    continuationPositions=provenance.count('continuation'),
                    bridgePositions=provenance.count('bridge'), interpolatedPositions=n,
                    maxReprojectionPx=round(residual,6))
    return dict(scene, coverage=coverage, provenance=provenance,
                positions=[[t,p.tolist() if tag else None]
                           for t,p,tag in zip(ts.tolist(),xyz,provenance)])


def consistency(scene, tracks, cues):
    """Repeatability under withheld depth. No real 3-D reference is available.

    Hold back floor neighbourhoods and the end of every long segment.
    Separately remove short internal runs from both pixels and depths.
    Upstream estimates can share source data with the withheld depths.
    """
    cam,ts,old,px = inputs(scene, tracks)
    ids = np.flatnonzero(np.isfinite(old[:,0]))
    runs = np.split(ids,1+np.flatnonzero(np.diff(ids)>1))
    hidden = np.zeros(len(ts),bool)
    dropout = hidden.copy()
    for run in runs:
        if len(run)>=10:
            hidden[run[-4:]] = True
        if len(run)>=14:
            dropout[run[5:7]] = True
    for e in cues:
        k = e['frame']
        hidden[max(0,k-4):k+5] = True
    hidden &= np.isfinite(old[:,0])
    hidden &= ~dropout
    base = old.copy()
    pixels = px.copy()
    base[hidden|dropout] = np.nan
    pixels[dropout] = np.nan
    supported = [e for e in cues if not dropout[e['supportFrames']].any()]
    replay,labels = reconstruct(ts,pixels,base,supported,cam)
    diff = np.linalg.norm(replay-old,axis=1)
    def summary(mask):
        errors = diff[mask & np.isfinite(diff)]
        return dict(recovered=len(errors), within35cm=int(np.sum(errors<=.35)),
                    over1m=int(np.sum(errors>1)),
                    medianM=float(np.median(errors)) if len(errors) else None,
                    p90M=float(np.quantile(errors,.9)) if len(errors) else None)
    methods = np.array([labels.get(i) for i in range(len(ts))],dtype=object)
    return dict(hiddenDepth=int(hidden.sum()), hiddenDepthAndPixel=int(dropout.sum()),
                measured=summary(hidden), interpolated=summary(dropout),
                byMethod={tag:summary(hidden & (methods==tag))
                          for tag in ('rebound','continuation','bridge')},
                physicalReference=False,scoreEligible=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene','track','bounces','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--verify',type=Path,help='Offline consistency audit against hidden depth estimates')
    args = parser.parse_args()
    with args.track.open() as tracks, args.bounces.open() as cues:
        original = json.loads(args.scene.read_text())
        rows = list(map(json.loads,tracks))
        events = list(map(json.loads,cues))
        out = extend(original,rows,events)
    if args.verify:
        with args.verify.open('x') as fp:
            json.dump(consistency(original,rows,events),fp,allow_nan=False,indent=2)
    with args.output.open('x') as fp:
        json.dump(out,fp,allow_nan=False,separators=(',',':'))
    print(json.dumps(out['coverage']))
