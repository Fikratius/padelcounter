"""Reconstruct a five-minute masked PLAI 164 trial on its own court plane.

No point labels. All coordinates are offline simulation hypotheses. The
20 m court is aligned by static landmarks, independently of rally outcomes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .plai_depth_prior import motion, smooth
from .plai_flash_scene import POSE, Camera, gravity, merge, project
from .plai_scene_extend import accept, check_rays, measurements
from .plai_sparse_recover import stabilize
from .plai_sparse_scene import _people

# Court corners, both service lines, net base and net tape in masked pixels.
MARKS = np.array([
    [0,20,0,380,201], [10,20,0,582,201],
    [0,16.95,0,365,213], [5,16.95,0,481,213], [10,16.95,0,596,213],
    [0,10,0,319,270], [5,10,0,481,270], [10,10,0,644,270],
    [0,3.05,0,112,465], [5,3.05,0,481,481], [10,3.05,0,858,471],
    [0,10,.92,310,241], [5,10,.88,481,242], [10,10,.92,652,241],
],float)


class WideCamera(Camera):
    def rays(self, pixels):
        """Invert the fitted radial lens even at the strongly distorted corners."""
        uv = (pixels-self.c)/self.f
        radius = np.linalg.norm(uv,axis=1)
        lo,hi = np.zeros_like(radius), np.full_like(radius,3.)
        for _ in range(36):
            r = (lo+hi)/2
            left = r*(1+self.k1*r*r+self.k2*r**4)<radius
            lo,hi = np.where(left,r,lo),np.where(left,hi,r)
        return uv*(.5*(lo+hi)/np.maximum(radius,1e-10))[:,None]


def geometry():
    import cv2
    from scipy.optimize import least_squares

    world, pixels = MARKS[:,:3].copy(), MARKS[:,3:].copy()
    k = np.diag([POSE['f']/2, POSE['f']/2, 1.])
    k[:2,2] = [480,270]
    dist = np.array([POSE['k1'], POSE['k2'], 0.,0.,0.])
    ok, r, t = cv2.solvePnP(world,pixels,k,dist)
    if not ok:
        raise ValueError('Unable to fit camera')
    world[:,0] = 10-world[:,0]
    def decode(x):
        rot = cv2.Rodrigues(x[:3])[0]
        return WideCamera(dict(POSE,R=rot,C=x[3:6],f=x[6]*2,k1=x[7],k2=x[8]))
    def residual(x):
        return np.r_[(project(decode(x),world)-pixels).ravel(),
                     (x[3]-5)/.1, x[4]/.18, (x[6]-360)/50, (x[7]+.1)/.1, x[8]/.1]
    initial = np.r_[r.ravel(),(-cv2.Rodrigues(r)[0].T@t).ravel(),k[0,0],dist[:2]]
    cam = decode(least_squares(residual,initial,loss='soft_l1',f_scale=2).x)
    rms = np.sqrt(np.mean(np.sum((project(cam,world)-pixels)**2,axis=1)))
    if not rms < 6 or not 2 < cam.center[2] < 6:
        raise ValueError(f'Unreliable landmarks {rms:.3f}')
    return cam, float(rms)


def positions(cam, track, n, *, metric_contacts=False):
    from sklearn.ensemble import ExtraTreesRegressor
    clock = np.arange(n)/30
    blank = {'source': 'PLAI', 'offline': True, 'physicalCapture': False, 'scoreEligible': False,
                 'synthetic': True, 'calibrationCertified': False, 'positions': [[float(t),None] for t in clock]}
    pts, xyz, pixels = measurements(blank, track, cam)
    ids = np.flatnonzero(np.isfinite(pixels[:,0]))
    xy = pixels[ids]
    if len(xy)<200:
        raise ValueError('Too few observed rays')
    uv = cam.rays(xy)
    anchors = merge(pts[ids], gravity(cam,ids,pts[ids],xy,uv))
    features, links, breaks, moving = motion(ids,xy)
    supported = sum(bool(moving[j]) for j in anchors)
    if supported < 150:
        # Revisit the same measured rays before abandoning a sparse scene.
        # Never blend incompatible paths or relax the minimum training set.
        from .plai_flash_scene import search_short_arcs

        anchors = merge(pts[ids], search_short_arcs(cam, ids, pts[ids], xy, uv))
        blank["arcSearch"] = {
            'method': "short_arcs", 'initialMoving': supported,
            'finalMoving': sum(bool(moving[j]) for j in anchors),
        }
    for j,p in anchors.items():
        xyz[ids[j]] = p
    fixed = np.isfinite(xyz[ids,0])
    use = moving & fixed
    if use.sum()<150:
        raise ValueError('Insufficient local arcs')
    model = ExtraTreesRegressor(n_estimators=48,random_state=42,min_samples_leaf=6,n_jobs=1)
    model.fit(features[use], np.linalg.norm(xyz[ids[use]]-cam.center,axis=1))
    # Keep the original training population. Constrain only observed rays
    # near a possible floor turn, without shifting unrelated prior estimates.
    contacts = {}
    if metric_contacts:
        from .plai_ground_arc import floor_anchors, stable_joins
        contacts = floor_anchors(cam, ids, xy, uv, anchors)
        contacts = stable_joins(pts[ids], xyz[ids], contacts)
        for j, p in contacts.items():
            xyz[ids[j]] = p
        fixed = np.isfinite(xyz[ids,0])
    rays = np.c_[uv, np.ones(len(uv))]@cam.rotation
    rays /= np.linalg.norm(rays,axis=1)[:,None]
    projected = smooth(pts[ids], cam.center, rays, xyz[ids], model.predict(features),links,breaks)
    valid = ((projected>=[.033,.033,.033]) & (projected<=[9.967,19.967,7])).all(axis=1)
    support = np.convolve(moving.astype(int),np.ones(5),mode='same')>=2
    extra = accept(pts,xyz,{int(i):p for i,p in zip(ids[valid & support & ~fixed],
                                                   projected[valid & support & ~fixed])})
    if metric_contacts:
        extra = stable_joins(pts, xyz, extra)
    provenance = [None]*n
    for j in anchors:
        provenance[ids[j]] = 'gravity_anchor'
    for j in contacts:
        provenance[ids[j]] = 'floor_arc_estimate'
    for i,p in extra.items():
        xyz[i] = p
        provenance[i] = 'bearing_with_depth_prior'
    check_rays(cam,xyz,pixels)
    blank.update(positions=[[float(t),p.tolist() if np.isfinite(p[0]) else None]
                            for t,p in zip(pts,xyz)],provenance=provenance,
                 coverage={'frames': n,'observations': len(ids),'gravityAnchors': len(anchors),
                               'estimatedDepths': len(extra),'renderedPositions': len(anchors)+len(extra)})
    if metric_contacts:
        blank["coverage"]["floorArcRays"] = len(contacts)
        blank["coverage"]["estimatedDepths"] += len(contacts)
        blank["coverage"]["renderedPositions"] += len(contacts)
    return blank


def players(cam, video):
    import av
    import cv2
    cv2.setNumThreads(1)
    def frames(step):
        with av.open(str(video)) as reader:
            if reader.streams.audio or len(reader.streams.video)!=1:
                raise ValueError('Expected silent court view')
            count = 0
            for i,f in enumerate(reader.decode(video=0)):
                count += 1
                if f.time is None:
                    raise ValueError('Missing camera clock')
                if i == 0:
                    first = f.time
                if f.width!=960 or f.height!=540 or abs(f.time-first-i/30)>.001:
                    raise ValueError('Invalid camera clock')
                if i%step and step != 4:
                    continue
                frame = f.to_ndarray(format='bgr24')
                if frame[:150,:335].mean()>2 or frame[:85,625:].mean()>2:
                    raise ValueError('Missing masks')
                if i%step == 0:
                    yield frame
            if count != 9000:
                raise ValueError('Expected a continuous five-minute excerpt')
    bg = np.median(list(frames(150)),axis=0).astype(np.uint8)
    observations = [_people(cam,f,bg) for f in frames(4)]
    ts = np.arange(len(observations))*4/30
    return [[float(t),ps] for t,ps in zip(ts,stabilize(ts,observations))]


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('video','track','out'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    camera, error = geometry()
    with args.track.open() as f:
        scene=positions(camera,list(map(json.loads,f)),9000)
    print(error,scene['coverage'],flush=True)
    scene.update(people=players(camera,args.video), audioUsed=False, landmarkRmsPx=error,
                 start=0,end=300,calibrationCertified=False)
    with args.out.open('x') as f:
        json.dump(scene,f,allow_nan=False,separators=(',',':'))
