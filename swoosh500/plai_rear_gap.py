"""Offline audit of balls disappearing below PLAI 219's masked source frame.

Use python -m swoosh500.plai_rear_gap track.jsonl > rear-report.json
Only original 960 x 540 image centres are input. Times use the 30 Hz source
frame clock. A good fit is conditional on a single ball, a rear-wall rebound,
no racket or side-wall intervention and this uncertified camera model. No
generated position is an observation or suitable for adjudicating a point.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from swoosh500.plai_flash_scene import LANDMARKS, Camera, project

RADIUS = .0325
G = 9.81
NAMES = {-1: 'floor_then_glass', 0: 'glass_only', 1: 'glass_then_floor'}


def _on_plane(camera, pixels, height=0):
    # Newton inverse of the radial lens polynomial, including the frame corners.
    uv = (pixels - camera.c) / camera.f
    radius2 = (uv * uv).sum(axis=1)
    scale = np.ones(len(uv))
    for _ in range(8):
        a = scale**2 * radius2
        distortion = 1 + camera.k1 * a + camera.k2 * a**2
        scale -= (distortion * scale - 1) / (1 + 3 * camera.k1 * a + 5 * camera.k2 * a**2)
    rays = np.c_[uv * scale[:, None], np.ones(len(uv))] @ camera.rotation
    return camera.center + (height - camera.center[2]) / rays[:, 2:] * rays


@lru_cache(maxsize=3)
def calibrate(shift=0):
    """Refit pose for each principal-point shift using only painted court geometry."""
    points = np.array(LANDMARKS, dtype=float)
    points[:, 0] = 10 - points[:, 0]
    # Static lines read at half resolution after both overlay masks. The two
    # lower sidelines constrain radial distortion outside the service line.
    rows = [370, 390, 410, 430, 450, 470, 490, 505]
    left = np.c_[[113, 97, 81, 66, 50, 34, 18, 6], rows]
    right = np.c_[[840, 856, 872, 888, 905, 921, 937, 949], rows]
    service = np.c_[np.arange(160, 820, 30), [
        357, 357, 357, 357, 357, 357, 356, 356, 355, 354.5, 354,
        353.5, 353, 352.5, 352, 351.5, 351, 350.5, 350, 349, 348, 347]]

    def make(params):
        x, y, z, roll, pitch, yaw, focal, k1, k2 = params
        c, s = np.cos(pitch), np.sin(pitch)
        base = np.array([[1., 0., 0.], [0., -s, -c], [0., c, -s]])
        rotation = (Rotation.from_euler('z', roll).as_matrix() @ base
                    @ Rotation.from_euler('z', yaw).as_matrix())
        return Camera(dict(C=[x, y, z], R=rotation, f=focal * 2, k1=k1, k2=k2,
                           c=[960, 540 + 2 * shift]))

    def residual(p):
        cam = make(p)
        errors = project(cam, points[:, :3]) - points[:, 3:]
        # Convert cross-line displacements in metres to approximate pixel
        # errors, discounting repeated samples along the same marking.
        return np.r_[errors.ravel(), 54 * (_on_plane(cam, left)[:, 0] - 10),
                     54 * _on_plane(cam, right)[:, 0],
                     44 * (_on_plane(cam, service)[:, 1] - 3.05),
                     p[7] * 8, p[8] * 24, cam.center[1] * 15]

    start = [4.95, -.03, 4.11, -.008, .7, .015, 365, -.1, .06]
    result = least_squares(residual, start, loss='soft_l1', f_scale=2, max_nfev=150)
    if not result.success:
        raise ValueError('Unstable court calibration')
    return make(result.x)


def trajectory(params, times, order):
    """Closed-form propagation with linear drag between instantaneous impacts.

    Anchor the common rear contact at (x, radius, z) and the floor at ball
    radius. For glass only, the second parameter is height instead of delay.
    """
    tw, dt, x, vx, vy, vz, ew, ef, friction, dx, dz, drag = params
    gravity = np.array([0., 0., G])

    def travel(v, h):
        elapsed = -np.expm1(-drag * h) / drag
        return elapsed[..., None] * v - ((h - elapsed) / drag)[..., None] * gravity

    def wall(v):
        return np.array([v[0] + dx, -ew * v[1], v[2] + dz])

    def floor(v):
        return v * np.array([friction, friction, -ef])

    incoming = np.array([vx, vy, vz])
    if order == 0:
        return (np.array([x, RADIUS, dt]) + travel(incoming, np.minimum(0, times - tw))
                + travel(wall(incoming), np.maximum(0, times - tw)))
    first = tw - dt if order < 0 else tw
    between = floor(incoming) if order < 0 else wall(incoming)
    displacement = travel(between, dt)
    second = between * np.exp(-drag * dt) + gravity * np.expm1(-drag * dt) / drag
    outgoing = wall(second) if order < 0 else floor(second)
    start = np.array([x, RADIUS, RADIUS])
    if order < 0:
        start[:2] -= displacement[:2]
    else:
        start[2] -= displacement[2]
    return (start + travel(incoming, np.minimum(0, times - first))
            + travel(between, np.clip(times - first, 0, dt))
            + travel(outgoing, np.maximum(0, times - first - dt)))


def _fit(camera, times, pixels, order, gap):
    split = np.searchsorted(times, 0)
    # A few ms of acquisition jitter affects along-track error much more
    # than transverse error. Estimate directions on training data alone.
    velocity = np.vstack([np.gradient(pixels[pos], times[pos], axis=0)
                          for pos in (slice(split), slice(split, None))])
    speed = np.linalg.norm(velocity, axis=1, keepdims=True)
    direction = velocity / np.maximum(speed, .1)
    shrink = 1 - 1 / np.sqrt(1 + (.004 * speed)**2)

    def residual(p):
        xyz = trajectory(p, times, order)
        # Clip only during optimisation. Invalid trajectories are rejected
        # by the independent geometry check before any positions are returned.
        q = (xyz - camera.center) @ camera.rotation.T
        uv = q[:, :2] / np.maximum(q[:, 2:], .9)
        rr = np.minimum((uv * uv).sum(axis=1, keepdims=True), 3)
        errors = camera.c + camera.f * uv * (1 + camera.k1 * rr + camera.k2 * rr**2) - pixels
        errors -= shrink * (errors * direction).sum(axis=1, keepdims=True) * direction
        bounds = np.clip(xyz, RADIUS, [10 - RADIUS, 20 - RADIUS, 7]) - xyz
        return np.r_[errors.ravel(), bounds.ravel() * 120, (p[6] - .75) / .11,
                     (p[7] - .73) / .11, (p[8] - .90) / .10, p[9] / 1.2,
                     p[10] / 1.6, (p[11] - .35) / .24]

    # The edge rays initialise depth only. The two flight branches share
    # restitution bounds, tangential wall impulse limits and weak priors.
    edges = _on_plane(camera, pixels[split - 1:split + 1], .42)
    x = np.clip(edges[:, 0].mean(), .25, 9.75)
    vx = np.clip((edges[1, 0] - edges[0, 0]) / gap, -6, 6)
    low = [-gap/2, .001, RADIUS, -15, -28, -15, .44, .42, .62, -3, -4, .06]
    high = [gap/2, .45, 10-RADIUS, 15, -2, -.5, .95, .94, 1.1, 3, 4, .85]
    if not order:
        low[1], high[1], high[5] = RADIUS, 2.92, 7.
    trials = []
    for offset in ((.04, .21) if order else (.9, 1.7)):
        initial = [0, offset, x, vx, -np.clip(1.7 / gap, 4, 14), -4 if order else 0,
                   .76, .74, .91, 0., 0., .28]
        trials.append(least_squares(residual, initial, bounds=(low, high),
                                    loss='soft_l1', f_scale=1.8, max_nfev=75, ftol=1e-6))
    return min(trials, key=lambda fit: fit.cost)


def _windows(frames, xy):
    # Reject side-only exits. Require a downward and an upward image track,
    # at least five observed centres on each side, no long internal breaks.
    delta = np.diff(frames)
    y = xy[:, 1]
    exits = ((delta >= 3) & (delta <= 21) & (np.maximum(y[:-1], y[1:]) > 490)
             & (np.minimum(y[:-1], y[1:]) > 350))
    for j in np.flatnonzero(exits):
        i, end = j, j + 1
        while i and delta[i-1] <= 2 and frames[j] - frames[i-1] <= 11:
            i -= 1
        while end < len(frames)-1 and delta[end] <= 2 and frames[end+1] - frames[j+1] <= 12:
            end += 1
        if j - i >= 4 and end - j >= 4 and y[j] - y[j-3] >= 10 and y[j+1] - y[j+4] >= 10:
            yield i, j, end


def _trial(camera, times, xy, train, gap):
    fits = {key: _fit(camera, times[train], xy[train], key, gap) for key in NAMES}
    ranked = sorted(fits, key=lambda k: fits[k].cost)
    key, alt = ranked[:2]
    fit = fits[key]
    p = fit.x
    wall, delay = p[:2]
    floor = wall + key * delay
    grid = np.r_[np.linspace(times[0], times[-1], 80), wall, floor]
    path = trajectory(p, grid, key)
    dense = trajectory(p, times, key)
    reasons = []
    if (not fit.success or np.any(path < RADIUS - 1e-5)
            or np.any(path > [10-RADIUS, 20-RADIUS, 7])
            or np.max(np.linalg.norm(np.diff(dense, axis=0), axis=1) / np.diff(times)) > 38
            or not times[1] < floor < times[-2]):
        reasons.append('geometry')
    at_wall = trajectory(p, np.array([wall]), key)[0]
    if at_wall[2] > 3 - RADIUS or not .18 < at_wall[0] < 9.82:
        reasons.append('corner_or_glass_height')
    if np.any((path - camera.center) @ camera.rotation[2] < .9):
        return dict(model=NAMES[key], reasons=['projection']), None
    error = np.linalg.norm(project(camera, dense) - xy, axis=1)
    omitted = error[~train]
    if np.median(omitted) > 2.5 or omitted.max() > 8 or np.percentile(error, 90) > 8 or error.max() > 13:
        reasons.append('pixel_error')
    margin = fits[alt].cost - fit.cost
    if margin < 8:
        reasons.append('alternative')
    if key:
        # A glancing pass or a stationary floor load is not a rebound.
        z = trajectory(p, floor + np.array([-.0005, 0, .0005]), key)[:, 2]
        incoming, outgoing = np.diff(z) / .0005
        if incoming > -.65 or outgoing < .35 or min(np.sum(times[train] < floor),
                                                    np.sum(times[train] > floor)) < 3:
            reasons.append('floor_support')
    if not key:
        reasons.append('no_floor_evidence')
    elif delay < 1/30:
        reasons.append('subframe_order')
    missing = np.arange(-gap/2 + 1/30, gap/2 - 1e-6, 1/30)
    hidden = trajectory(p, missing, key)
    if np.any((hidden - camera.center) @ camera.rotation[2] < .9):
        return dict(model=NAMES[key], reasons=['projection']), None
    if not np.any(project(camera, hidden)[:, 1] >= 540):
        reasons.append('no_bottom_exit')
    report = dict(model=NAMES[key], reasons=reasons, cost=round(float(fit.cost), 2),
                  margin=round(float(margin), 2), delayMs=round(float(delay*1000), 1) if key else None,
                  medianPx=round(float(np.median(error)), 2),
                  heldMedianPx=round(float(np.median(omitted)), 2),
                  heldMaxPx=round(float(omitted.max()), 2))
    return report, (wall, floor, hidden)


def _analyse_window(frames, xy, split):
    start, stop = int(frames[split-1]), int(frames[split])
    gap = (stop-start) / 30
    mid = (start+stop) / 60
    times = frames / 30 - mid
    train = np.ones(len(times), dtype=bool)
    train[split-3::-4] = False
    train[split+2::4] = False
    result = dict(exitFrame=start, returnFrame=stop, supportFrames=frames[train].tolist(),
                  withheldFrames=frames[~train].tolist(), status='uncertain',
                  observed=False, confirmed=False, scoreEligible=False)
    trials = []
    paths = []
    for shift in (0, -8, 8):
        trial, path = _trial(calibrate(shift), times, xy, train, gap)
        trials.append(dict(centreShiftPx=shift, **trial))
        paths.append(path)
    # A second partition is a veto only. It cannot rescue a failed fit.
    # It asks whether a single inlier could have determined the order.
    if all(set(trial['reasons']) <= {'subframe_order'} for trial in trials):
        alternate = np.ones(len(times), dtype=bool)
        alternate[split-2::-4] = False
        alternate[split+1::4] = False
        trial, path = _trial(calibrate(0), times, xy, alternate, gap)
        trials.append(dict(centreShiftPx=0, alternateHoldout=frames[~alternate].tolist(), **trial))
        paths.append(path)
    result['trials'] = trials
    reasons = {reason for trial in trials for reason in trial['reasons']}
    if len({trial['model'] for trial in trials}) != 1:
        reasons.add('unstable_order')
    if not reasons:
        wall, floor, hidden = paths[0]
        if any(max(abs(a - wall), abs(b - floor)) > .02 or
               np.max(np.linalg.norm(c - hidden, axis=1)) > .25 for a, b, c in paths[1:]):
            reasons.add('unstable_path')
        else:
            result.update(status='hypothesis', order=trials[0]['model'],
                          glassTime=round(float(mid+wall), 5), floorTime=round(float(mid+floor), 5),
                          modelOnly=[dict(frame=k, xyz=np.round(x, 4).tolist(), observed=False,
                                          scoreEligible=False)
                                     for k, x in enumerate(hidden, start+1)])
    result['reasons'] = sorted(reasons)
    return result


def audit(rows):
    rows = list(rows)
    allowed = {'frame', 't', 'x', 'y', 'readyFrame', 'provenance', 'scoreEligible', 'appearance'}
    previous = -1
    for q in rows:
        if not isinstance(q, dict) or not {'frame', 'x', 'y', 't', 'readyFrame'} <= q.keys():
            raise ValueError('Missing masked source fields')
        i, x, y = q['frame'], q['x'], q['y']
        if (set(q) - allowed or type(i) is not int or i <= previous or
                not abs(q['t'] - i / 30) < 1e-6 or q.get('scoreEligible') is not False
                or q.get('provenance') != 'source_candidate' or type(q['readyFrame']) is not int
                or q['readyFrame'] < i or not 0 <= x < 960 or not 0 <= y < 540
                or (x < 337 and y < 153) or (x >= 623 and y < 83)):
            raise ValueError('Expected ordered masked PLAI source centres')
        previous = i
    frames = np.array([r['frame'] for r in rows], dtype=int)
    xy = np.array([[r['x'], r['y']] for r in rows]).reshape(-1, 2)
    events = []
    for i, j, end in _windows(frames, xy):
        result = _analyse_window(frames[i:end+1], xy[i:end+1], j-i+1)
        result['evidenceReadyFrame'] = max(q['readyFrame'] for q in rows[i:end+1])
        events.append(result)
    counts = Counter(e.get('order', 'uncertain') for e in events)
    return dict(offline=True, scoreEligible=False, calibrationCertified=False,
                windows=len(events), counts=dict(counts), events=events)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track', type=Path)
    args = parser.parse_args()
    with args.track.open() as source:
        print(json.dumps(audit([json.loads(line) for line in source]), allow_nan=False))
