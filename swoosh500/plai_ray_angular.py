"""Provisional bearing continuity from one net camera at a time.

Run python -m swoosh500.plai_ray_angular optical.jsonl > angular.jsonl

Output side is the viewing half of the court. Direction is the measured unit
vector in net coordinates (length, width, height), angularSpeed is in rad/s.
No distance, contact, winner or point is inferred. A separate range estimate
at the same time may share observations and is not independent evidence.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .plai_ray_range import RangeTracker

EPS = 1.e-7
LOOK = .10


@dataclass
class Bearing:
    t: float
    side: int
    camera: str
    direction: np.ndarray
    sigma: float
    identity: str


def _bearing(ray, t):
    vector = np.array(ray['direction'], float)
    vector /= np.linalg.norm(vector)
    if ray['side']*vector[0] <= 0 or ray['angularSigma'] >= .05:
        return
    return Bearing(t, ray['side'], ray['camera'], vector, ray['angularSigma'], ray['observationId'])


def _evaluate(q, rows):
    if len(rows) < 4 or rows[-1].t-rows[0].t < .08-EPS:
        return
    t = np.array([p.t-q.t for p in rows])
    if np.diff(np.sort(np.r_[0., t])).max() > .07+EPS:
        return
    vectors = np.array([p.direction for p in rows])
    dot = vectors @ q.direction
    if dot.min() < .85:
        return
    # A tangent plane centred on the measured bearing avoids angle wraparound.
    obs = vectors/dot[:, None] - q.direction
    sigma = np.array([p.sigma for p in rows])
    speed = np.linalg.norm(np.diff(obs, axis=0), axis=1) / np.diff(t)
    if speed.max() > 16 or np.linalg.norm(obs, axis=1).max() < max(.018, 5*q.sigma):
        return
    # The zero-time observation is omitted from the fit. Require a moving
    # angular fragment and agreement at that time before releasing the ray.
    design = np.column_stack((np.ones_like(t), t, t*t))
    weighted = design / sigma[:, None]
    coeff = np.linalg.lstsq(weighted, obs/sigma[:, None], rcond=None)[0]
    errors = np.linalg.norm((design @ coeff - obs)/sigma[:, None], axis=1)
    target = np.linalg.norm(coeff[0])/q.sigma
    if (np.max(errors) > 3.5 or np.mean(errors**2) > 3.5
            or target > 3. or np.linalg.norm(coeff[1]) < .08):
        return
    return dict(t=q.t, side=q.side, camera=q.camera, direction=q.direction.tolist(),
                observationId=q.identity, supportIds=[p.identity for p in rows],
                angularSpeed=float(np.linalg.norm(coeff[1])), holdoutSigma=float(target),
                scoreEligible=False, confirmed=False)


def _fit(q, rows):
    same = [r[q.camera] for r in rows if q.camera in r and r[q.camera] is not q]
    for a, b in [(-.17, LOOK), (-.1, LOOK), (-.17, 0.)]:
        result = _evaluate(q, [r for r in same if a-EPS <= r.t-q.t <= b+EPS])
        if result:
            return result


def forecast(packets):
    """Release an existing ray at most once per tick, within .5 s of capture."""
    check = RangeTracker()
    history, pending = deque(), deque()
    segment = 0
    last_t = watermark = -1.
    for i, p in enumerate(packets):
        if not isinstance(p, dict):
            raise ValueError('Expected optical frame')
        if i == 0 and p.get('schema') == 'swoosh-rays-v1':
            continue
        t, ready, rays = p.get('t'), p.get('readyAt'), p.get('candidates')
        if (not all(type(v) in (float, int) and isfinite(v) for v in (t, ready))
                or t < 0 or t <= last_t or ready < max(watermark, t)):
            raise ValueError('Invalid optical clock')
        check._check(rays, t, ready)
        last_t, watermark = t, ready
        if rays:
            if len({r['side'] for r in rays}) > 1 or len({r['camera'] for r in rays}) != len(rays):
                segment += 1
            else:
                row = {r['camera']: b for r in rays if (b := _bearing(r, t))}
                if row:
                    side = rays[0]['side']
                    if history and (t-history[-1][0] > .07+EPS or history[-1][1] != side):
                        segment += 1
                    item = (t, side, segment, row)
                    history.append(item)
                    pending.append(item)
        while pending and pending[0][0] <= t-LOOK+EPS:
            stamp, _, index, row = pending.popleft()
            if watermark-stamp > .5+EPS:
                continue
            window = [r for _, _, n, r in history if n == index]
            valid = [item for q in row.values() if (item := _fit(q, window))]
            if valid:
                best = min(valid, key=lambda item: item['holdoutSigma'])
                yield dict(best, readyAt=watermark, monoTarget=len(row) == 1, segment=index)
        while history and t-history[0][0] > .31+EPS:
            history.popleft()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical', type=Path)
    args = parser.parse_args()
    with args.optical.open() as source:
        for item in forecast(map(json.loads, source)):
            print(json.dumps(item, allow_nan=False, separators=(',', ':')))
