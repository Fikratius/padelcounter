"""Offline monocular reconstruction of distant flights for the quartet renderer.

Revisit the native 720x360 rear crop before spatial decimation. Fit local
appearance and range only to previously reconstructed rays, without a game
clock, winner, endpoint or event input. Depth is an estimate for simulation.
The separate referee must consume only detections from re-rendered pixels.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .plai_depth_prior import motion, smooth
from .plai_flash import track
from .plai_flash_scene import Camera, POSE, project
from .plai_scene_extend import accept, check_rays


def packets(lines, n):
    counts, chunks = [], []
    for i, line in enumerate(lines):
        v = np.fromstring(line, dtype=float, sep=' ')
        if len(v) < 1 or v[0] != i or (len(v)-1) % 17 or len(v) > 205:
            raise ValueError('Invalid crop packet')
        data = v[1:].reshape(-1, 17)
        x, y = data[:,1:3].T
        if not (np.isfinite(data).all() and np.all((x>=0)&(x<720)&(y>=0)&(y<360))):
            raise ValueError('Invalid crop coordinates')
        data = data[~(((x<76)&(y<308))|((x>=644)&(y<166)))]
        chunks.append(data)
        counts.append(len(data))
    if len(counts) != n or not sum(counts):
        raise ValueError('Missing camera frames')
    idx = np.repeat(np.arange(n), counts)
    a = np.concatenate(chunks)
    # Native and half-resolution centres use the centre of their pixel.
    xy = (a[:,1:3]+[599.5,-.5])*.5
    if not np.all((a[:,3:5] >= 1)&(a[:,3:5]<=27)):
        raise ValueError('Bad blob shape')
    return idx, xy, a


def appearance(a):
    score, x, y, w, h, size, peak, u, v, contrast, colour, bg, noise, local, core, active, halo = a.T
    return np.column_stack([score, y, w, h, size, peak, u, v, contrast, colour, bg,
                            noise, local, core, active, halo, peak-bg, v-u,
                            np.minimum(w,h), size/(w*h), np.abs(w-h), core/size,
                            (peak-bg)/(contrast+1)])


def source(scene):
    if (scene.get('source') != 'PLAI' or scene.get('offline') is not True
            or scene.get('physicalCapture') is not False or scene.get('synthetic') is not True
            or scene.get('scoreEligible') is not False or scene.get('calibrationCertified') is not False
            or 'nativeRecovery' in scene):
        raise ValueError('Expected original offline simulation')
    clock = np.array([t for t,_ in scene['positions']])
    old = np.array([p if p is not None else [np.nan]*3 for _,p in scene['positions']])
    if (len(clock)<30 or len(clock)!=len(scene['provenance']) or not np.isfinite(clock).all()
            or not np.all(np.abs(np.diff(clock)-1/30)<.005)
            or old.shape!=(len(clock),3)
            or not all(p is None or np.isfinite(p).all() for t,p in scene['positions'])):
        raise ValueError('Bad scene')
    return clock, old


def centres(cam, xyz, tags, raw):
    """Learn from high-support old arcs. Classify distractors within the same frames."""
    from sklearn.ensemble import ExtraTreesClassifier
    idx, xy, a = raw
    known = np.isfinite(xyz[:,0]) & ~np.isin(tags, ['range_prior','interpolated','bridge'])
    ref = np.full((len(xyz),2),np.nan)
    ref[known] = project(cam,xyz[known])
    dist = np.linalg.norm(ref[idx]-xy,axis=1)
    closest = np.full(len(ref),np.inf)
    np.minimum.at(closest, idx, np.where(np.isfinite(dist),dist,np.inf))
    fit = (closest[idx]<1.9) & ((dist==closest[idx])|(dist>6))
    positive = dist[fit]<1.9
    if min(positive.sum(),(~positive).sum()) < 100:
        raise ValueError('Insufficient native appearance examples')
    features = appearance(a)
    model = ExtraTreesClassifier(n_estimators=48,max_depth=17,min_samples_leaf=3,
                                 random_state=602,n_jobs=1,class_weight='balanced')
    model.fit(features[fit],positive)
    prob = np.zeros(len(idx))
    valid = (a[:,0]>15)&(a[:,12]<63)
    prob[valid] = model.predict_proba(features[valid])[:,1]
    keep = np.flatnonzero(prob>=.21)
    frames = [[] for _ in range(len(xyz))]
    for j in keep:
        frames[idx[j]].append((*xy[j].tolist(),float(prob[j])))
    out = list(track(frames))
    if len(out)<30:
        raise ValueError('Insufficient supported tracks')
    ids = np.array([r['frame'] for r in out])
    px = np.array([[r['x'],r['y']] for r in out])
    candidate = np.searchsorted(idx, ids)
    for k in range(len(ids)):
        j=candidate[k]
        while j<len(idx) and idx[j]==ids[k] and (xy[j,0]!=px[k,0] or xy[j,1]!=px[k,1]):
            j+=1
        if j==len(idx) or idx[j]!=ids[k]:
            raise ValueError('Unmeasured centre')
        candidate[k]=j
    return ids, px, features[candidate], prob[candidate]


def distant_motion(idx, xy, probability):
    """Detect coherent slow motion where frame-by-frame speed is inconclusive.

    Use a full seven-frame span and a linearity test in the source image.
    The middle bearing must be observed. Nothing is interpolated or moved.
    """
    n = len(idx)
    result = np.zeros(n, bool)
    if n < 7:
        return result
    window = np.lib.stride_tricks.sliding_window_view
    frames = window(idx, 7)
    pixels = window(xy, 7, axis=0)
    strength = window(probability, 7)
    moving = pixels[:,:,-1]-pixels[:,:,0]
    travel = np.linalg.norm(moving, axis=1)
    span = frames[:,-1]-frames[:,0]
    offset = (frames-frames[:,:1])/span[:,None]
    path = pixels[:,:,:1]+moving[:,:,None]*offset[:,None,:]
    error = np.linalg.norm(pixels-path,axis=1)
    ok = ((span<=8) & (travel>=.60*span) & (travel<=4*span)
          & (np.max(error,axis=1)<1.4)
          & (np.sum(strength>=.60,axis=1)>=4)
          & (strength.mean(axis=1)>=.56))
    result[3:-3] = ok
    return result


def reconstruct(cam, ts, xyz, tags, obs, slow=False):
    """Range from local angular motion and blob size, regularised by nearby arcs."""
    from sklearn.ensemble import ExtraTreesRegressor
    ids, xy, descriptors, strength = obs
    px = np.full((len(ts),2),np.nan)
    px[ids] = xy
    known = np.isfinite(xyz[:,0])
    existing = np.flatnonzero(known)
    pixels = project(cam,xyz[known])
    err = np.linalg.norm(px[known]-pixels,axis=1)
    matched = np.zeros(len(ts),bool)
    matched[existing[err<2.2]] = True
    # Preserve old centres and depths, including positions outside the crop.
    px[existing] = pixels
    seq = np.flatnonzero(np.isfinite(px[:,0]))
    dest = np.searchsorted(seq,ids)
    features, links, turns, active = motion(seq,px[seq])
    features = np.column_stack((features[dest],descriptors))
    train = (matched[ids] & active[dest]
             & ~np.isin(tags[ids],['range_prior','interpolated','bridge']))
    if train.sum() < 120:
        raise ValueError('Insufficient range support')
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=5,random_state=12,n_jobs=1)
    model.fit(features[train],np.linalg.norm(xyz[ids[train]]-cam.center,axis=1))
    prior = np.zeros(len(seq))
    prior[dest] = model.predict(features)
    known_here = known[seq]
    prior[known_here] = np.linalg.norm(xyz[seq[known_here]]-cam.center,axis=1)
    unit = np.c_[cam.rays(px[seq]),np.ones(len(seq))]@cam.rotation
    unit /= np.linalg.norm(unit,axis=1)[:,None]
    proposed = smooth(ts[seq],cam.center,unit,xyz[seq],prior,links,turns)[dest]
    inside = ((proposed>=[.033,10.,.033]) & (proposed<=[9.967,19.967,7])).all(axis=1)
    moving = np.zeros(len(ts),bool)
    moving[seq] = active
    sustained = np.convolve(moving.astype(int),np.ones(7),mode='same')>=2
    if slow:
        coherent = np.zeros(len(ts),bool)
        coherent[ids] = distant_motion(ids,xy,strength)
        # Only neighbours with a measured dot are allowed into the proposal set.
        sustained |= (np.convolve(coherent.astype(int),np.ones(5),mode='same')>=1) & (px[:,1]<140)
    use = inside & ~known[ids] & sustained[ids] & (strength>=.30)
    raw = {int(i):p for i,p in zip(ids[use],proposed[use])}
    valid = accept(ts,xyz,raw)
    joined = known.copy()
    joined[list(valid)] = True
    support = np.convolve(joined.astype(int),np.ones(9),mode='same')
    out = {i:p for i,p in valid.items() if support[i]>=4}
    recon = np.full_like(xyz,np.nan)
    for i,p in out.items():
        recon[i] = p
    check_rays(cam,recon,px)
    return out, px


def extend(scene, raw, verify=False, slow=False):
    ts, xyz = source(scene)
    tags = np.array(scene['provenance'],object)
    cam = Camera(POSE)
    old = xyz.copy()
    hide = (np.arange(len(ts))//300%6==1) & np.isfinite(xyz[:,0])
    if verify:
        xyz[hide] = np.nan
    obs = centres(cam, xyz, tags, raw)
    updates, px = reconstruct(cam,ts,xyz,tags,obs,slow)
    if verify:
        held = np.flatnonzero(hide & (old[:,1]>10) &
                              ~np.isin(tags,['range_prior','interpolated','bridge']))
        shared = np.array([i for i in held if i in updates],int)
        if not len(shared):
            raise ValueError('No test overlap')
        err = np.linalg.norm(old[shared]-np.array([updates[i] for i in shared]),axis=1)
        dx = np.linalg.norm(px[shared]-project(cam,old[shared]),axis=1)
        return dict(hiddenFar=len(held), recovered=len(shared),
                    withinThreePixels=int((dx<3).sum()), medianPixelError=float(np.median(dx)),
                    medianMetres=float(np.median(err)), p90Metres=float(np.quantile(err,.9)),
                    independentGroundTruth=False)
    rows = list(scene['positions'])
    rays = []
    for i,p in updates.items():
        tags[i]='native_far'
        rows[i]=[float(ts[i]),p.tolist()]
        rays.append([int(i),*px[i].tolist()])
    total = int(np.isfinite(old[:,0]).sum())+len(updates)
    stats = dict(nativeTracks=len(obs[0]),newFar=len(updates),
                 newDeep=sum(int(p[1]>16.95) for p in updates.values()),
                 scoreEligible=False, estimatedDepth=True, rays=rays)
    if slow:
        stats['slowMotion']=True
    coverage = dict(scene['coverage'],renderedPositions=total,
                    sourcePositions=total-scene['coverage'].get('interpolatedPositions',0))
    return dict(scene,positions=rows,provenance=tags.tolist(),coverage=coverage,nativeRecovery=stats)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('scene','spots','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--check', type=Path)
    cli.add_argument('--slow', action='store_true')
    args=cli.parse_args()
    scene=json.loads(args.scene.read_text())
    with args.spots.open() as f:
        raw=packets(f,len(scene['positions']))
    result=extend(scene,raw,slow=args.slow)
    with args.output.open('x') as f:
        json.dump(result,f,allow_nan=False,separators=(',',':'))
    print({k:v for k,v in result['nativeRecovery'].items() if k!='rays'},flush=True)
    if args.check:
        report=extend(scene,raw,True,args.slow)
        with args.check.open('x') as f:
            json.dump(report,f,indent=2,allow_nan=False)
        print(report)
