"""Offline geometric sensitivity of a one-sided four-camera net rig.

Project reconstructed ball centres only. No referee predictions, video labels
or game events enter the calculation. A transmitted centre is an optical
opportunity, not a detection. This module never changes the production rig.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark.twin.optics import Rig

REPLAY = 49307  # plai_quartet.prepare
THRESHOLD = .5
SIGMA_PX = .5
MAX_SIGMA_Y = .5
MIN_DIAMETER = 2.
LAYOUTS = {
    'nominal': {},
    'lower': dict(z=.70),
    'higher': dict(z=.805),
    'inward': dict(yaw=18.),
    'outward': dict(yaw=32.),
    'short': dict(baseline=.09),
    'wide': dict(baseline=.14),
    'closer': dict(gap=.008),
    'aligned': dict(aligned=True),
    'wideAligned': dict(baseline=.14, aligned=True),
    'closeAligned': dict(baseline=.14, gap=.008, aligned=True),
    'field120': dict(baseline=.14, gap=.008, aligned=True, hfov=120., vfov=100.),
    'field130': dict(baseline=.14, gap=.008, aligned=True, hfov=130., vfov=105.),
    'depth': dict(baseline=.14, gap=.008, aligned=True, yaw=18.),
    'net': dict(baseline=.14, gap=.008, aligned=True, yaw=32.),
}


def camera_rig(seed, width=640, mount=1, *, aligned=False, **changes):
    """Match the quartet renderer, with paired random perturbations.

    Registration centres both entrance pupils between wires as closely as
    allowed by their fixed separation. Keep residual errors of up to 3 mm.
    """
    rng = np.random.default_rng([seed, 872])
    rig = Rig(width=width, height=width*5//8, mount=mount,
              pitch=rng.uniform(.045,.049), wire=rng.uniform(.0028,.0038),
              phase_x=rng.uniform(-.011,.011), phase_z=rng.uniform(-.011,.011),
              pupil=rng.uniform(.0011,.002), **changes)
    if aligned:
        nearest = round(rig.baseline/rig.pitch)
        # With an odd number of cells between pupils, the middle is a wire.
        phase = 0. if nearest % 2 else rig.pitch/2
        rig = replace(rig, phase_x=phase+rig.phase_x*3/11,
                      phase_z=rig.pitch/2+rig.phase_z*3/11)
    return rig


def diameter(camera, xyz, depth):
    """Equivalent disk diameter in pixels, as in benchmark.twin.render.frame_ball.

    Use the determinant of the projected covariance ellipse with radial
    distortion. Only evaluate on points in front of the lens.
    """
    q = (xyz-camera.o)@camera.basis[:, :2]/depth[:, None]
    rho2 = np.sum(q*q, axis=1)
    radial = camera.k1*rho2
    determinant = camera.fx*camera.fy*(1+radial)*(1+3*radial)
    return .065/depth*np.sqrt(np.abs(determinant)*np.sqrt(1+rho2))


def rays(camera, positions):
    """Test field of view, then the port, tape and mesh at the image centre of the ball."""
    uv, depth = camera.project(positions)
    x, y = uv.T
    inside = ((depth >= .05) & (x >= 0) & (x < camera.w) & (y >= 0) & (y < camera.h)
              & (camera.side*(positions[:, 1]-10) > 0))
    valid = np.flatnonzero(inside)
    transmission = np.zeros(len(positions))
    mask = camera.mask()
    transmission[valid] = mask[y[valid].astype(int), x[valid].astype(int)]/255.
    clear = transmission >= THRESHOLD
    large = np.zeros(len(positions), dtype=bool)
    large[clear] = diameter(camera, positions[clear], depth[clear]) >= MIN_DIAMETER
    return inside, clear, large


def depth_sigma(pair, xyz):
    """Linearised standard deviation in longitudinal metres for two independent views.

    Differentiate all four pixel coordinates w.r.t. X,Y,Z in court space.
    Eliminate nuisance coordinates X,Z via the projection onto their span.
    A singular geometry is never counted as a precision opportunity.
    """
    step = 1e-4
    gradients = []
    for camera in pair:
        uv = camera.project(xyz)[0]
        gradients.append(np.stack([(camera.project(xyz+d)[0]-uv)/step
                                   for d in np.eye(3)*step], axis=2))
    dx, dy, dz = np.concatenate(gradients, axis=1).transpose(2,0,1)
    def remove(v, basis):
        norm = np.sum(basis*basis, axis=1)
        scale = np.sum(v*basis, axis=1)/np.maximum(1e-20, norm)
        return v-basis*scale[:, None]
    residual = remove(remove(dy, dx), remove(dz, dx))
    length = np.linalg.norm(residual, axis=1)
    return np.divide(SIGMA_PX, length, out=np.full(len(length), np.inf), where=length > 1e-9)


def coverage(rig, seed, xyz):
    """Use two independent optical origins on each half, all on one side of the net."""
    fov, one, two, precision, large = np.zeros((5, len(xyz)), dtype=bool)
    cams = rig.channels(seed, True)
    for pair in (cams[:2], cams[2:]):
        a, b = [rays(c, xyz) for c in pair]
        fov |= a[0] | b[0]
        one |= a[1] | b[1]
        large |= a[2] | b[2]
        stereo = a[1] & b[1]
        two |= stereo
        precision[stereo] = depth_sigma(pair, xyz[stereo]) <= MAX_SIGMA_Y
    return np.stack((fov, one, two, precision, large))


def source(data):
    if (data.get('source') != 'PLAI' or data.get('synthetic') is not True
            or data.get('offline') is not True or data.get('physicalCapture') is not False
            or data.get('scoreEligible') is not False):
        raise ValueError('Expected an offline PLAI reconstruction')
    frames = data['positions']
    if not frames or len(frames) != len(data['provenance']):
        raise ValueError('Missing provenance')
    xyz = np.array([p for t, p in frames if p is not None], dtype=float)
    if xyz.ndim != 2 or xyz.shape[1:] != (3,) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite reconstructed XYZ values')
    times = np.array([t for t, p in frames])
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError('Expected chronological frames')
    original = np.array([kind == 'original' for (_, p), kind in zip(frames, data['provenance'])
                         if p is not None])
    return xyz, original


def crossings(frames, count=6):
    """Return compact indices of uninterrupted crossings, separated from source gaps.

    Each row contains the nearest 'count' positions before and after a sign
    change. Exclude teleports and recrossings. This is not a contact label.
    """
    stamps = np.array([t for t, _ in frames])
    xyz = np.array([p if p is not None else [np.nan]*3 for _, p in frames])
    y = xyz[:, 1]-10.
    dt = np.diff(stamps)
    link = (dt < .045) & (np.linalg.norm(np.diff(xyz, axis=0), axis=1) < 45*dt)
    indices = np.cumsum(np.isfinite(y))-1
    selected = []
    for i in np.flatnonzero(y[1:]*y[:-1] < 0):
        start, end = i-count+1, i+1+count
        if (start >= 0 and end <= len(frames) and link[start:end-1].all()
                and np.all(y[start:i+1]*y[i] > 0) and np.all(y[i+1:end]*y[i+1] > 0)):
            selected.append(indices[start:end])
    return np.asarray(selected, dtype=int).reshape(-1, 2*count)


def handoff(trials, spans, n):
    """Fraction with a clear centre on each half in n ticks on either side."""
    mid = spans.shape[1]//2
    before = trials[:, 1, spans[:, mid-n:mid]].any(axis=2)
    after = trials[:, 1, spans[:, mid:mid+n]].any(axis=2)
    return round(float((before & after).mean()*100), 3) if len(spans) else None


def compare(data, seeds, width=640, mount=1):
    if width not in (640, 1280) or not seeds:
        raise ValueError('Choose a supported resolution and at least one installation')
    xyz, original = source(data)
    dist = xyz[:, 1]-10
    masks = dict(all=np.ones(len(xyz), bool), original=original, near=dist < 0,
                 far=dist > 0, net=abs(dist) <= 1, ends=abs(dist) >= 7,
                 low=xyz[:, 2] < .3)
    spans = crossings(data['positions'])
    tests = {}
    for label, dims in LAYOUTS.items():
        scores = [coverage(camera_rig(k, width, mount, **dims), k, xyz) for k in seeds]
        trials = np.stack(scores)
        results = {}
        for key, choose in masks.items():
            if not choose.any():
                continue
            percent = trials[:,:,choose].mean(axis=2)*100
            results[key] = {
                measure: dict(mean=round(float(values.mean()), 3),
                              minimum=round(float(values.min()), 3),
                              maximum=round(float(values.max()), 3),
                              first=round(float(values[0]), 3))
                for measure, values in zip(('fov', 'visible', 'stereo', 'depth', 'large'), percent.T)
            }
        tests[label] = dict(changes=dims, zones=results,
                            handoffPercent={str(n): handoff(trials, spans, n) for n in (1,3,6)})
    return dict(schema='optical-layout-v1', synthetic=True, scoreEligible=False, width=width,
                seeds=seeds, mount=mount, sourceFrames=len(data['positions']),
                denominators={key: int(mask.sum()) for key, mask in masks.items()},
                minTransmission=THRESHOLD, sigmaPixel=SIGMA_PX, maxSigmaYM=MAX_SIGMA_Y,
                minDiameterPx=MIN_DIAMETER, continuousCrossings=len(spans), layouts=tests)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene', type=Path)
    cli.add_argument('--width', type=int, choices=(640,1280), default=640)
    cli.add_argument('--mount', type=int, choices=(-1,1), default=1)
    cli.add_argument('--trials', type=int, default=12)
    args = cli.parse_args()
    if args.trials < 1:
        cli.error('At least one trial is required')
    cv2.setNumThreads(1)
    raw = args.scene.read_bytes()
    report = compare(json.loads(raw), list(range(REPLAY, REPLAY+args.trials)),
                     args.width, args.mount)
    print(json.dumps(dict(report, sceneSha256=hashlib.sha256(raw).hexdigest()), indent=2))
