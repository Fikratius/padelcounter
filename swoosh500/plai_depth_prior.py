"""Offline preparation of uncertain short arcs for a four-camera simulation.

Learn a range prior from well-conditioned fragments in the same source view.
The model sees image kinematics only. Its output is not a score, contact or
measurement. New centres MUST coincide with a measured, masked source ray.
On short arcs the prior can dominate, especially with no depth anchors nearby.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from .plai_close import observations
from .plai_flash_scene import Camera, POSE, project
from .plai_scene_extend import accept


def load(scene, tracks):
    if (scene.get('source') != 'PLAI' or scene.get('offline') is not True
            or scene.get('synthetic') is not True or scene.get('scoreEligible') is not False
            or scene.get('physicalCapture') is not False or 'rangePrior' in scene):
        raise ValueError('Expected original offline reconstruction')
    cam = Camera(POSE)
    rows = observations(tracks)
    if len(rows) < 5 or len(scene['positions']) < 5:
        raise ValueError('Insufficient source observations')
    pts = np.array([t for t, _ in scene['positions']])
    xyz = np.array([p if p is not None else [np.nan]*3 for t,p in scene['positions']])
    idx = np.rint(rows[:, 0]*30).astype(int)
    if (len(pts) != len(scene['provenance']) or idx.min()<0 or idx.max()>=len(pts)
            or not np.all(np.isfinite(pts)) or xyz.shape != (len(pts), 3)
            or any(p is not None and not np.isfinite(p).all() for _, p in scene['positions'])
            or np.max(abs(np.diff(pts)-1/30)) > .005):
        raise ValueError('Clock mismatch')
    xy = rows[:,1:]
    keep = np.isfinite(xyz[idx,0])
    if not keep.any() or np.max(np.linalg.norm(project(cam,xyz[idx[keep]])-xy[keep],axis=1))>.11:
        raise ValueError('Measurements and source anchors do not agree')
    unit = np.column_stack((cam.rays(xy), np.ones(len(idx)))) @ cam.rotation
    unit /= np.linalg.norm(unit, axis=1)[:,None]
    return cam, idx, xy, pts, xyz, unit


def motion(idx, xy):
    """Return local features, connected links and a plausible-motion flag."""
    dt = np.diff(idx)
    vel = np.diff(xy, axis=0) / dt[:,None]
    speed = np.linalg.norm(vel, axis=1)
    ok = (dt <= 3) & (speed < 61)
    cosine = (vel[:-1]*vel[1:]).sum(axis=1)/np.maximum(.1,speed[:-1]*speed[1:])
    rough = np.linalg.norm(np.diff(vel,axis=0),axis=1)
    broken = (cosine < .42) & (rough > 3.5)
    active = ok & (speed > np.clip(.011*(xy[1:,1]+52),1.55,6.))
    steady = ~broken & active[1:] & active[:-1]
    moving = np.r_[False, steady, False]
    ft = [abs(xy[:,0]-475),xy[:,1]]
    for k in (-6,-3,-1,1,3,6):
        j = np.clip(np.arange(len(idx))+k,0,len(idx)-1)
        d = idx[j]-idx
        u = (xy[j]-xy)/np.where(d,d,1)[:,None]
        u[(abs(d)>abs(k)+2) | (np.linalg.norm(u,axis=1)>60)]=0
        ft += [u[:,0]*np.sign(xy[:,0]-475),u[:,1],np.linalg.norm(u,axis=1)]
    return np.column_stack(ft),ok,broken,moving


def smooth(pts, origin, rays, old, prior, linked, broken):
    """Banded least squares on distances, with a gravity term and robust turns."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    n = len(prior)
    known = np.isfinite(old[:,0])
    fixed = np.linalg.norm(old-origin,axis=1)
    interval = np.diff(pts)
    norm = 1/interval
    # Penalise velocity changes, relative to the expected change due to gravity.
    a,b,c = norm[:-1], -(norm[:-1]+norm[1:]), norm[1:]
    gravity = (interval[1:]+interval[:-1])*.5*(-9.81)
    joint = linked[1:] & linked[:-1]
    weight = np.where(known,1/.025,1/1.6)
    target = np.where(known,fixed,prior)
    result = target.copy()
    def system(parts, diagonal):
        return diags(parts,diagonal,shape=(n-len(parts)+1,n),format='csr')
    accel = [system([a*u[:-2],b*u[1:-1],c*u[2:]], [0,1,2]) for u in rays.T]
    vel = [system([-norm*u[:-1],norm*u[1:]], [0,1]) for u in rays.T]
    reg = diags(weight**2,0,format='csr')
    for v in vel:
        reg = reg+v.T@diags(linked/19**2,0)@v
    base = np.where(broken, 1/9., 1/1.15)*joint
    w = base
    for _ in range(4):
        mat = reg
        for design in accel:
            mat = mat + design.T@diags(w**2,0)@design
        rhs = weight**2*target + accel[2].T@(w**2*gravity)
        result = spsolve(mat,rhs)
        err = np.linalg.norm(np.stack([d@result for d in accel],axis=1)
                             -gravity[:,None]*[0,0,1],axis=1)
        w = base * np.minimum(1.,2.8/np.maximum(err,.01))
    return origin+rays*result[:,None]


def complete(scene, tracks, verify=False):
    from sklearn.ensemble import ExtraTreesRegressor
    cam, idx, xy, pts, xyz, unit = load(scene, tracks)
    features, linked, broken, moving = motion(idx, xy)
    if not np.isfinite(features).all():
        raise ValueError('Invalid image observations')
    old = xyz[idx].copy()
    known = np.isfinite(old[:,0])
    hide = np.zeros(len(idx),bool)
    if verify:
        # Hide contiguous blocks of depths, including the anchors outside the
        # working track. No frame number, labels or outcomes in the regressor.
        hold = np.arange(len(pts))//300 % 6 == 1
        xyz[hold] = np.nan
        hide = hold[idx] & known
    fit = known & ~hide & moving
    if fit.sum() < 200:
        raise ValueError('Insufficient local depth supervision')
    model = ExtraTreesRegressor(n_estimators=40,random_state=518,min_samples_leaf=6,n_jobs=1)
    model.fit(features[fit],np.linalg.norm(old[fit]-cam.center,axis=1))
    prior = model.predict(features)
    projection = smooth(pts[idx],cam.center,unit,xyz[idx],prior,linked,broken)
    # Keep one neighbour of sustained movement. Disallow a clipped or
    # boundary-snapped path, which could invent a floor or glass contact.
    supported = np.convolve(moving.astype(int),[1,1,1,1,1],mode='same')>=2
    inside = ((projection>=[.033,.033,.033]) & (projection<=[9.967,19.967,7])).all(axis=1)
    mask = (~known | hide) & supported & inside
    props = {int(i): p for i,p in zip(idx[mask],projection[mask])}
    valid = accept(pts,xyz,props)
    ids = np.array(sorted(valid),dtype=int)
    kept = []
    for block in np.split(ids,1+np.flatnonzero(np.diff(ids)>3)):
        if len(block)>=4:
            kept.extend(block)
    kept=np.asarray(kept,int)
    if len(kept):
        xyz[kept]=[valid[i] for i in kept]
    meta=dict(trainingDepths=int(fit.sum()), added=len(kept), measuredOnly=True,
              scoreEligible=False, calibrationCertified=False)
    if verify:
        available = hide & np.isfinite(xyz[idx,0])
        delta = np.linalg.norm(old[available]-xyz[idx[available]],axis=1)
        return dict(hidden=int(hide.sum()), reconstructed=len(delta),
                    median=float(np.median(delta)) if len(delta) else None,
                    p90=float(np.quantile(delta,.9)) if len(delta) else None,
                    wrongHalf=int(np.sum((old[available,1]-10)*(xyz[idx[available],1]-10)<0)),
                    within1m=int(np.sum(delta<=1)), truth='other monocular estimates')
    tags = scene['provenance'].copy()
    rows = scene['positions'].copy()
    for i in kept:
        tags[i]='range_prior'
        rows[i]=[float(pts[i]),xyz[i].tolist()]
    if len(kept):
        uv = project(cam,xyz[kept])
        if np.max(np.linalg.norm(uv-xy[np.searchsorted(idx,kept)],axis=1))>.11:
            raise ValueError('Changed source ray')
    total = int(np.isfinite(xyz[:,0]).sum())
    return dict(scene, positions=rows, provenance=tags, rangePrior=meta,
                coverage=dict(scene['coverage'], priorPositions=len(kept),
                              sourcePositions=total-scene['coverage'].get('interpolatedPositions', 0),
                              renderedPositions=total))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','track','out'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--check',type=Path)
    args=cli.parse_args()
    data=json.loads(args.scene.read_text())
    raw=list(map(json.loads,args.track.read_text().splitlines()))
    result=complete(data,raw)
    with args.out.open('x') as f:
        json.dump(result,f,separators=(',',':'),allow_nan=False)
    print(result['coverage'],flush=True)
    if args.check:
        with args.check.open('x') as f:
            json.dump(complete(data,raw,True),f,indent=2)
