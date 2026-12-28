"""Causal court-coordinate range hypotheses from the two pairs of net cameras.

Run python -m swoosh500.plai_ray_range optical.jsonl > range.jsonl
No player tracks, scene coordinates, match state, references or audio. Input
bearings are in net coordinates. Output xyz is in metres on the 10 x 20 m
court, net at y=10. A flight requires two other stereo frames and a total of
four support frames. Camera ranges correspond to observationIds in order.
sigma and velocitySigma are local fit heuristics in metres and m/s, excluding
identification mistakes and calibration bias. travelSign is the sign of vy
only when |vy| exceeds twice velocitySigma. segment is a continuity window,
not proof of ball identity. All outputs are provisional, never contact evidence.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np

EPS = 1e-8
LOOK = .12
LAG = .50
G = 9.81
FIELDS = {'camera', 'side', 'origin', 'direction', 'angularSigma', 'observationId',
          'provenance', 'readyAt'}


@dataclass
class Sample:
    t: float
    side: int
    origins: np.ndarray
    directions: np.ndarray
    noise: np.ndarray
    ids: list


def _sample(t, rays):
    origin = np.array([r['origin'] for r in rays], float)[:, [1, 0, 2]] + [5, 10, 0]
    direction = np.array([r['direction'] for r in rays], float)[:, [1, 0, 2]]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return Sample(t, rays[0]['side'], origin, direction,
                  np.array([r['angularSigma'] for r in rays]), [r['observationId'] for r in rays])


def _inside(xyz, side):
    x, y, z = xyz.T
    d = (y - 10) * side
    return np.all((x >= 0) & (x <= 10) & (d > 0) & (d <= 10) & (z >= 0) & (z <= 7))


def _pair(q):
    """One-frame stereo with angle, gap, uncertainty and strict court gates."""
    if len(q.ids) != 2:
        return
    a, b = q.directions
    cosine = a @ b
    sine2 = 1 - cosine**2
    if sine2 < .015**2:
        return
    delta = q.origins[1] - q.origins[0]
    u, v = q.directions @ delta
    ranges = np.array([u - cosine*v, cosine*u - v]) / sine2
    if ranges.min() <= .045:
        return
    points = q.origins + ranges[:, None] * q.directions
    gap = np.linalg.norm(points[0] - points[1])
    sigma = np.sqrt((np.sum((ranges * q.noise)**2) + gap**2 / 4) / sine2)
    xyz = points.mean(axis=0)
    if gap <= .12 and sigma <= .35 and _inside(xyz, q.side):
        return dict(method='pair', xyz=xyz.tolist(), sigma=float(sigma),
                    velocity=None, velocitySigma=None, supportIds=[])


def _errors(points, origins, directions, noise):
    delta = points - origins
    depth = np.sum(delta * directions, axis=1)
    if np.any(depth <= .045):
        return
    residual = np.linalg.norm(delta - depth[:, None]*directions, axis=1)
    return residual / np.maximum(.003, depth * noise)


def _trajectory(target, rows):
    """Fit on other frames only. Target bearings select or reject a fit."""
    if len(rows) < 4 or rows[-1].t - rows[0].t < .06 - EPS:
        return
    anchors = [r for r in rows if len(r.ids) == 2]
    if (len(anchors) < 2 or min(abs(r.t-target.t) for r in anchors) > .08 + EPS
            or any(np.linalg.norm(r.origins[0]-r.origins[1]) < EPS for r in anchors)):
        return
    times = np.array([r.t-target.t for r in rows for _ in r.ids])
    origins = np.concatenate([r.origins for r in rows])
    directions = np.concatenate([r.directions for r in rows])
    noise = np.concatenate([r.noise for r in rows])
    # Transverse projection P annihilates the unknown distance along each
    # bearing. Solve P * (x + dt*v + gravity - camera) = 0 in metres.
    projection = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    gravity = np.zeros_like(origins)
    gravity[:, 2] = -.5 * G * times**2
    depth = np.full(len(times), 6.)
    correction = np.zeros_like(origins)
    jacobian = projection
    # Initialise with point-to-ray least squares, then refine the angle using
    # Gauss-Newton. For a camera displacement y, bearing d, P=I-dd', depth
    # D=d'y, the residual is P y / D and its derivative (P - (P y / D)d') / D.
    # When the 3 mm noise floor is active, keep the metric residual instead.
    for _ in range(5):
        scale = np.maximum(.003, depth * noise).repeat(3)
        design = np.concatenate([jacobian, times[:, None, None]*jacobian], axis=2)
        weighted = design.reshape(-1, 6) / scale[:, None]
        normal = weighted.T @ weighted
        rhs = (jacobian @ (origins-gravity)[:, :, None]).reshape(-1) - correction.reshape(-1)
        try:
            state = np.linalg.solve(normal, weighted.T @ (rhs / scale))
        except np.linalg.LinAlgError:
            return
        x, v = state[:3], state[3:]
        path = x + times[:, None]*v + gravity
        depth = np.sum((path-origins) * directions, axis=1)
        if depth.min() <= .045:
            return
        correction = (path-origins) - depth[:, None]*directions
        correction[depth*noise < .003] = 0.
        tangent = correction / depth[:, None]
        jacobian = projection - tangent[:, :, None] * directions[:, None, :]
    if not _inside(x, target.side) or not _inside(path, target.side) or np.linalg.norm(v) > 42:
        return
    errors = _errors(path, origins, directions, noise)
    chi = errors @ errors / (2*len(errors)-6)
    if chi > 2.5 or errors.max() > 4:
        return
    held = _errors(x, target.origins, target.directions, target.noise)
    if held is None or held.max() > 2.5:
        return
    try:
        cov = np.linalg.inv(normal) * (2*max(1., chi))
    except np.linalg.LinAlgError:
        return
    # Maximum absolute row sum upper-bounds the largest principal variance
    # under this local model. It does not account for a wrong ball identity.
    sigma = np.sqrt(np.abs(cov[:3, :3]).sum(axis=1).max() + .05**2)
    speed_sigma = np.sqrt(np.abs(cov[3:, 3:]).sum(axis=1).max() + 1.)
    if not sigma <= min(.9, .12 * abs(x[1]-10) + .1):
        return
    return dict(method='flight', xyz=x.tolist(), velocity=v.tolist(), sigma=float(sigma),
                velocitySigma=float(speed_sigma), heldOutResidual=float(held.max()),
                supportIds=[k for r in rows for k in r.ids])


def _estimate(q, rows):
    direct = _pair(q)
    # Split at an impulse instead of fitting a parabola through it.
    tried = set()
    for start, stop in [(-.24, LOOK), (-.12, LOOK), (-.08, .08), (-.20, 0.), (0., LOOK)]:
        arc = [p for p in rows if p is not q and start-EPS <= p.t-q.t <= stop+EPS]
        if len(arc) < 4 or (arc[0].t, arc[-1].t) in tried:
            continue
        tried.add((arc[0].t, arc[-1].t))
        flight = _trajectory(q, arc)
        if flight:
            if direct:
                diff = np.linalg.norm(np.subtract(flight['xyz'], direct['xyz']))
                if diff > 2 * np.hypot(flight['sigma'], direct['sigma']) + .05:
                    return direct
            return flight
    return direct


class RangeTracker:
    """Release on the first packet at least .12 s later, within .5 s of capture.

    Suitable for 30 or 50 Hz cameras with ~.2 s input delay. At EOF the
    unfinished window is withheld. A late packet cannot amend earlier output.
    """

    def __init__(self):
        self.rows = deque()
        self.pending = deque()
        self.recent = {}
        self.cameras = {}
        self.segment = 0
        self.last = self.watermark = -np.inf

    def _check(self, rays, t, ready):
        if not isinstance(rays, list) or len(rays) > 8:
            raise ValueError('Invalid camera packet')
        for key, stamp in tuple(self.recent.items()):
            if t-stamp > 1:
                del self.recent[key]
        ids = set()
        for r in rays:
            if not isinstance(r, dict) or set(r) != FIELDS:
                raise ValueError('Expected raw optical measurements only')
            key, camera, side = r['observationId'], r['camera'], r['side']
            vectors = np.array([r['origin'], r['direction']], float)
            if (not isinstance(camera, str) or not camera or side not in (-1, 1)
                    or vectors.shape != (2, 3) or not np.isfinite(vectors).all()
                    or not 1e-8 < np.linalg.norm(vectors[1]) < np.inf
                    or not isinstance(key, str) or not key or key in self.recent or key in ids
                    or r['provenance'] != 'input_ray' or not t <= r['readyAt'] <= ready
                    or not 0 < r['angularSigma'] < np.inf):
                raise ValueError('Invalid or unavailable camera ray')
            pose = (side, *vectors[0])
            if self.cameras.get(camera, pose) != pose:
                raise ValueError('Camera moved within recording')
            self.cameras[camera] = pose
            if sum(p[0] == side for p in self.cameras.values()) > 2:
                raise ValueError('Too many cameras on one side')
            ids.add(key)
        self.recent.update(dict.fromkeys(ids, t))

    def push(self, frame):
        # Strip all player and game context. No scene or score inputs.
        t, ready, rays = frame['t'], frame['readyAt'], frame['candidates']
        if (not isfinite(t) or not isfinite(ready) or t <= self.last
                or ready < max(t, self.watermark)):
            raise ValueError('Invalid acquisition or release clock')
        self._check(rays, t, ready)
        self.last, self.watermark = t, ready
        if rays:
            sides = {r['side'] for r in rays}
            if (ready-t > LAG+EPS or len(sides) != 1 or
                    len({r['camera'] for r in rays}) != len(rays) or len(rays) > 2):
                self.segment += 1
            else:
                q = _sample(t, rays)
                if self.rows and (t-self.rows[-1][1].t > .06+EPS or
                                  q.side != self.rows[-1][1].side):
                    self.segment += 1
                self.rows.append((self.segment, q))
                self.pending.append((self.segment, q))
        results = []
        while self.pending and t-self.pending[0][1].t >= LOOK-EPS:
            segment, q = self.pending.popleft()
            if ready-q.t > LAG+EPS:
                continue
            est = _estimate(q, [p for j, p in self.rows if j == segment])
            if est is not None:
                xyz, v = est['xyz'], est['velocity']
                travel = None
                if v and abs(v[1]) > 2 * est['velocitySigma']:
                    travel = 1 if v[1] > 0 else -1
                ranges = np.linalg.norm(xyz - q.origins, axis=1)
                results.append(dict(t=q.t, readyAt=ready, side=q.side, segment=segment,
                                    distanceToNetM=abs(xyz[1]-10), cameraRangeM=ranges.tolist(),
                                    travelSign=travel,
                                    observationIds=q.ids, observed=False, confirmed=False,
                                    scoreEligible=False, **est))
        while self.rows and t-self.rows[0][1].t > .36+EPS:
            self.rows.popleft()
        return results


def forecast(packets):
    tracker = RangeTracker()
    for n, frame in enumerate(packets):
        if n == 0 and frame.get('schema') == 'swoosh-rays-v1':
            continue
        yield from tracker.push(frame)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical', type=Path)
    args = parser.parse_args()
    with args.optical.open() as source:
        for item in forecast(map(json.loads, source)):
            print(json.dumps(item, allow_nan=False, separators=(',', ':')))
