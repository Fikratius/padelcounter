"""Offline experimental 079 scene recovery from a pinned, already masked montage.

Use the original source PTS, never montage time, for dynamics. Keep three
independent minute-long intervals. Read only the montage and intake metadata.
No scoring, training, audio, player identities, or winner labels are inputs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .plai_flash_scene import Camera, POSE, physical, project


MONTAGE = 'b5b5523fba4b9e070053914f8c67dbd2970a7190843074d5304ba5522427f86c'
INTAKE = 'dbfd05ff12368269dbc2370a7582f60a7830e617d6df79d3daf1fecd83995da7'
# 960 x 540 court markings, from the first masked frames only. Use the
# existing PLAI lens as a prior but solve for this installation's pose.
MARKS = np.array([
    [0,20,0,373,73], [10,20,0,572,73],
    [0,16.95,0,357,88], [5,16.95,0,473,88], [10,16.95,0,589,88],
    [5,10,0,474,152], [10,10,0,646,151],
    [0,3.05,0,121,364], [5,3.05,0,479,356], [10,3.05,0,816,344],
    [5,10,.88,475,122], [10,10,.92,656,121],
], float)


def geometry(marks=MARKS):
    import cv2
    intrinsics = np.diag([POSE['f']/2, POSE['f']/2, 1.])
    intrinsics[:2, 2] = np.array(POSE['c'])/2
    distortion = np.array([POSE['k1'], POSE['k2'], 0., 0., 0.])
    world, image = marks[:, :3].copy(), marks[:, 3:].copy()
    ok, r, t = cv2.solvePnP(world, image, intrinsics, distortion)
    if not ok:
        raise ValueError('PLAI court pose could not be determined')
    rot = cv2.Rodrigues(r)[0]
    camera = Camera(dict(POSE, C=(-rot.T@t).ravel(), R=rot))
    world[:, 0] = 10-world[:, 0]
    rms = np.sqrt(np.mean(np.sum((project(camera, world)-image)**2, axis=1)))
    if not rms < 5 or not 3 < camera.center[2] < 5:
        raise ValueError('PLAI court geometry incompatible')
    return camera, float(rms)


def _decode(video, count=1440):
    import av
    with av.open(str(video), format='mov', options={'protocol_whitelist': 'file'}) as reader:
        if len(reader.streams.video) != 1 or len(reader.streams) != 1:
            raise ValueError('Expected a silent montage')
        i = -1
        for i, f in enumerate(reader.decode(video=0)):
            if (i >= count or f.width != 960 or f.height != 540 or f.time is None
                    or not abs(f.time-i/8) <= 1e-4):
                raise ValueError('Unexpected frame or montage time')
            frame = f.to_ndarray(format='bgr24')
            if frame[:145, :330].mean() > 2 or frame[:74, 634:].mean() > 2:
                raise ValueError('Missing visual masks')
            frame[:153, :337] = frame[:83, 623:] = 0
            yield frame
        if i+1 != count:
            raise ValueError('Incomplete montage')


def _dots(prior, frame, following, bg, *, local_colour=False):
    """Small isolated yellow or white positive changes against both neighbours."""
    import cv2
    b, g, r = cv2.split(frame)
    delta = cv2.subtract(g, cv2.max(cv2.max(prior[:, :, 1], following[:, :, 1]), bg[:, :, 1]))
    yellow = cv2.subtract(g, b)
    if local_colour:
        # Small bright dots inherit the court colour after chroma subsampling.
        # The red bias of a white/yellow dot may include its local background,
        # but should not exceed it. Compare positive excesses in unsigned BGR.
        excess = cv2.subtract(r, g)
        colour = (excess < 58) | (excess <= cv2.subtract(bg[:, :, 2], bg[:, :, 1]))
    else:
        colour = cv2.subtract(r, g) < 58
    y, x = np.nonzero((delta > 13) & (g > 93) & colour
                       & ((yellow > 9) | (delta > 46)))
    mask = np.zeros_like(g)
    mask[y, x] = 255
    clutter = cv2.boxFilter((cv2.absdiff(g, bg[:,:,1])>20).astype('uint8'),
                            cv2.CV_16U, (21,21), normalize=False)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (max(w, h) > 25 or abs(x+w/2-475) > 170+.95*y
                or (x < 337 and y < 153) or (x+w > 623 and y < 83)):
            continue
        rect = np.s_[y:y+h, x:x+w]
        density = int(clutter[y+h//2,x+w//2])
        if density > max(90, 2*w*h+38):
            continue
        weights = np.where(mask[rect], delta[rect], 0).astype(float)
        if weights.sum() < 46:
            continue
        quality = weights.max()+.7*yellow[rect].max()-2*abs(w-h)-15*(w*h == 1)-.45*density
        if quality < 40:
            continue
        u = x+.5+np.dot(weights.sum(axis=0), np.arange(w))/weights.sum()
        v = y+.5+np.dot(weights.sum(axis=1), np.arange(h))/weights.sum()
        found.append((quality, u, v))
    return sorted(found, reverse=True)[:7]


def _people(camera, frame, bg):
    """Approximate anonymous feet from silhouette changes over the static court."""
    import cv2
    diff = cv2.absdiff(frame, bg)
    mask = (cv2.max(diff[:, :, 1], diff[:, :, 2]) > 32).astype('uint8')
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((10, 6), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= 65]
    feet = [[x+w*.5, y+h] for x, y, w, h in boxes]
    if not feet:
        return []
    rays = np.c_[camera.rays(np.asarray(feet)), np.ones(len(feet))]@camera.rotation
    detected = []
    for ray, (x, y, w, h) in zip(rays, boxes):
        if ray[2] >= 0 or y+h > 537 or y+h < 67:
            continue
        pos = camera.center - camera.center[2]/ray[2]*ray
        if not (0 <= pos[0] <= 10 and 0 <= pos[1] <= 20):
            continue
        expected = np.linalg.norm(np.diff(project(camera, np.array([pos, pos+[0, 0, 1.7]])),axis=0))
        if .39*expected < h < 1.65*expected and .13*h < w < 1.9*h:
            detected.append((abs(math.log(h/expected)), pos[:2]))
    keep = []
    for _, xy in sorted(detected, key=lambda row:row[0]):
        if (sum((q[1]<10) == (xy[1]<10) for q in keep) < 2 and
                all(math.dist(q, xy) > .7 for q in keep)):
            keep.append(xy.tolist())
    return keep


def observations(video, camera, rms, lengths, patch=None, *, local_colour=False):
    """Update the background each minute. Break motion only between clips."""
    import cv2
    cv2.setNumThreads(1)
    kwargs = {'local_colour': True} if local_colour else {}
    count = sum(lengths)
    backgrounds, sample = [], []
    for i, frame in enumerate(_decode(video, count)):
        if i % 20 == 0:
            sample.append(frame)
        if i % 480 == 479:
            backgrounds.append(np.median(np.stack(sample), axis=0).astype('uint8'))
            sample.clear()

    frames = _decode(video, count)
    offset = 0
    for length in lengths:
        bg = backgrounds[offset//480]
        dots, features, people = [[]], [[]], []
        prior = current = None
        for i in range(length):
            following = next(frames)
            if prior is not None:
                row = _dots(prior, current, following, bg, **kwargs)
                dots.append(row)
                if patch is not None:
                    features.append(patch(current, prior, following, bg, row))
            bg = backgrounds[(offset+i)//480]
            people.append(_people(camera, following, bg))
            prior, current = current, following
        offset += length
        yield camera, rms, dots+[[]], features+[[]], people
    # Exhaust the second decode so its final frame count is validated too.
    next(frames, None)


def observe(video):
    for cam, rms, dots, _, people in observations(video, *geometry(), (480,)*3):
        yield cam, rms, dots, people


def _arc(camera, times, xy):
    """Gravity scale via an overdetermined fit to five or more adjacent rays.

    Same model as plai_ballistic.fit, but use the sparse source PTS. Reject
    poorly determined range and preserve the measured bearing of each dot.
    """
    if len(times)<5 or not np.all((np.diff(times)>.09) & (np.diff(times)<.145)):
        return
    dt = times-np.mean(times)
    uv = camera.rays(xy)
    rays = np.c_[uv, np.ones(len(dt))]
    a = np.zeros((len(dt), 2, 3))
    a[:, :, :2] = np.eye(2)
    a[:, :, 2] = -uv
    design = np.concatenate([a, a*dt[:,None,None]], axis=2)
    gravity = -4.905*dt[:,None]**2*camera.rotation[:,2]
    b = -np.einsum('ijk,ik->ij', a, gravity)
    depth = np.ones(len(dt))
    for _ in range(2):
        matrix = (design/depth[:,None,None]).reshape(-1,6)
        p, _, rank, _ = np.linalg.lstsq(matrix, (b/depth[:,None]).ravel(), rcond=None)
        if rank < 6 or not 3 < np.linalg.norm(p[3:]) < 36:
            return
        q = p[:3]+p[3:]*dt[:,None]+gravity
        depth = q[:,2]
        if depth.min()<1 or depth.max()>24:
            return
    error = camera.f*np.linalg.norm(q[:,:2]/depth[:,None]-uv, axis=1)
    rms = float(np.sqrt(np.mean(error**2)))
    if rms>1.5 or error.max()>3.0:
        return
    inv = np.linalg.pinv(matrix)
    sigma = max(.65,rms)/camera.f*np.linalg.norm(inv[2]+dt[:,None]*inv[5],axis=1)
    if sigma.max()>1.2 or (sigma/depth).max()>.15:
        return
    xyz = camera.center+(rays*depth[:,None])@camera.rotation
    if not physical(xyz) or not physical(camera.center+q@camera.rotation):
        return
    if np.linalg.norm(project(camera,xyz)-xy,axis=1).max()>.1:
        return
    return xyz, rms, float(sigma.max())


def _tracks(ts, dots):
    """Branch on image-speed uncertainty, without jumping missing frames."""
    for i, row in enumerate(dots):
        tracks = [[(u,v)] for _,u,v in row]
        for j in range(i+1,min(i+8,len(ts))):
            links = []
            for tr in tracks:
                x,y = tr[-1]
                for _,u,v in dots[j]:
                    dx,dy = u-x,v-y
                    speed = math.hypot(dx,dy)
                    if speed<2 or speed>260:
                        continue
                    if len(tr)>1:
                        sx,sy = tr[-2]
                        ratio = (ts[j]-ts[j-1])/(ts[j-1]-ts[j-2])
                        vx,vy = (x-sx)*ratio,(y-sy)*ratio
                        # Image speed changes under perspective. The gravity
                        # component is downward and increases nearer the lens.
                        fall = (.12*max(y,0)+11)*(ts[j]-ts[j-1])**2*9.81
                        if math.hypot(dx-vx,dy-vy-fall)>9+.52*max(speed,math.hypot(vx,vy)):
                            continue
                    path = tr+[(u,v)]
                    links.append(path)
                    if len(path)>=5 and math.dist(path[0],path[-1])>=56:
                        yield i,j,np.array(path)
            tracks = links
            if not tracks:
                break


def recover(camera, ts, dots):
    candidates = []
    for i,j,xy in _tracks(ts,dots):
        arc = _arc(camera,ts[i:j+1],xy)
        if arc is not None:
            trajectory, rms, sigma = arc
            candidates.append((i,j,trajectory,rms+sigma))
    # A conflicting path of comparable support vetoes the shared samples.
    selected = {}
    for i,j,xyz,error in candidates:
        for k,q in enumerate(xyz,i):
            selected.setdefault(k,[]).append((j-i+1,error,q))
    keep = {}
    for i,options in selected.items():
        n,_,q = min(options,key=lambda x:(-x[0],x[1]))
        if all(math.dist(q,p)<.85 for m,_,p in options if m>=n*.75):
            keep[i]=q
    # Never bridge a gap or render isolated remnants of rejected fits.
    runs = []
    for i in sorted(keep):
        if (not runs or i!=runs[-1][-1]+1 or
                math.dist(keep[i-1],keep[i])>38*(ts[i]-ts[i-1]) or
                not physical(np.array([keep[i-1],keep[i]]))):
            runs.append([])
        runs[-1].append(i)
    accepted = {i:keep[i].tolist() for run in runs if len(run)>=4 for i in run}
    return accepted, candidates


def _grid(ts, keep, arcs, count=1800):
    """Separate 30 Hz rendering hypothesis, strictly inside an accepted pair.

    Only consecutive measured frames belonging to the same flight qualify.
    Never extrapolate a single accepted dot. Provenance distinguishes measured
    bearings (whose depths are inferred) from entirely modelled samples.
    """
    if np.max(np.abs(ts*30-np.rint(ts*30)))>.04:
        raise ValueError('Source timestamps are not on a 30 Hz grid')
    ticks = np.rint(ts*30).astype(int)
    pos = [None]*count
    provenance = [None]*count
    for i,p in keep.items():
        k = ticks[i]
        pos[k], provenance[k] = p, 'measured_ray'
        if i+1 not in keep:
            continue
        a,b = np.asarray(p),np.asarray(keep[i+1])
        if not any(first <= i < last and math.dist(xyz[i-first],a)<.4
                   and math.dist(xyz[i+1-first],b)<.4 for first,last,xyz,_ in arcs):
            continue
        dt = ts[i+1]-ts[i]
        if not .09<dt<.145 or math.dist(a,b)>36*dt:
            continue
        end = ticks[i+1]
        u = np.linspace(0,1,end-k+1)[:,None]
        points = (1-u)*a+u*b
        points[:,2] += 4.905*dt**2*u[:,0]*(1-u[:,0])
        if physical(points):
            for j,q in enumerate(points[1:-1],k+1):
                pos[j],provenance[j] = q.tolist(),'gravity_between_adjacent_rays'
    return [[i/30,p] for i,p in enumerate(pos)],provenance


def scenes(camera, rms, clip, dots, people, *, length=480, montage=MONTAGE, intake=INTAKE):
    stamps = np.asarray(clip['ptsMs'])
    if (stamps.shape!=(length,) or stamps.dtype.kind not in 'iu'
            or not np.all((np.diff(stamps)>=99)&(np.diff(stamps)<=135))
            or len(dots)!=length or len(people)!=length):
        raise ValueError('Incomplete or invalid PLAI clip')
    ts=(stamps-stamps[0])/1000.
    keep, arcs = recover(camera,ts,dots)
    coverage = dict(sourceFrames=len(ts), sourcePositions=len(keep),
                    gravityWindows=len(arcs), candidateDots=sum(map(len,dots)),
                    peopleCounts=[sum(len(row)==n for row in people) for n in range(5)])
    common = dict(source='PLAI', montageSha256=montage, intakeSha256=intake,
                  start=0,end=length//8,offset=int(stamps[0])/1000., physicalCapture=False,
                  synthetic=True,offline=True,scoreEligible=False,audioUsed=False,
                  calibrationCertified=False, landmarkRmsPx=round(rms,4),
                  people=[[float(t),p] for t,p in zip(ts,people)])
    raw = dict(common,coverage=coverage,positions=[[float(t),keep.get(i)] for i,t in enumerate(ts)],
               provenance=['measured_ray' if i in keep else None for i in range(len(ts))])
    positions, provenance = _grid(ts,keep,arcs,length*30//8)
    dense = dict(common,positions=positions,provenance=provenance,
                 coverage=dict(coverage,renderFrames=len(positions),
                               modelledPositions=provenance.count('gravity_between_adjacent_rays')))
    return raw,dense


def _pin(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
            raise ValueError('Unexpected SHA-256 for pinned PLAI input')


def run(video, intake, output):
    _pin(video,MONTAGE)
    _pin(intake,INTAKE)
    clips=json.loads(intake.read_bytes())['clips']
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    for i,(camera,rms,dots,people) in enumerate(observe(video)):
        results.append(scenes(camera,rms,clips[i],dots,people))
    _pin(video,MONTAGE)
    _pin(intake,INTAKE)
    for i,(raw,dense) in enumerate(results):
        for suffix,doc in (('',raw),('-30hz',dense)):
            with (output/f'079-{i}{suffix}.json').open('x') as f:
                json.dump(doc,f,separators=(',',':'),allow_nan=False)
    return [r[1]['coverage'] for r in results]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('video','intake','output'):
        parser.add_argument(name,type=Path)
    print(json.dumps(run(**vars(parser.parse_args())),allow_nan=False))
