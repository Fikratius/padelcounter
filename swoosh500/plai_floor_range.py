"""Estimate metric positions around a low turn with one fixed net lens.

Assume that a resolved low change of elevation is a bounce.  The centre
of the ball then lies one radius above the plane of the court, giving the
otherwise unobservable distance scale.  Fit both arcs jointly, allowing the
bounce to happen between exposures.  Reject suspect solutions rather than
manufacturing positions in blind spots. A low racket stroke can mimic the
same pattern, so these estimates are never independent confirmation of a
bounce or admissible on their own as evidence to award a point.

Depth is the absolute normal distance to the net in metres. The returned
sigma is a local estimate conditional on the trajectory model. It excludes
uncertainty in the nature of the contact and possible tracking errors.
A positive floorMargin indicates that the court plane explains the bearings
better than both elevated alternatives tested. This diagnostic is a change
in weighted squared residual, not a calibrated probability.
"""

import json
from collections import deque
from math import hypot, isfinite
from pathlib import Path

import numpy as np

from swoosh500 import rig_input
from swoosh500.plai_ray_range import RangeTracker
from swoosh500.plai_rig_judge import HEADER

G = 9.81
DRAG = 0.22
RADIUS = 0.0325
GAP = 0.09
BEFORE = 0.23
AFTER = 0.16
EPS = 1.0e-8


def _fit(rows, idx, latest):
    times = np.array([r[0] for r in rows])
    origins = np.array([r[1]["origin"] for r in rows], float)
    directions = np.array([r[1]["direction"] for r in rows], float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    noise = np.array([r[1]["angularSigma"] for r in rows])
    if np.max(noise) > 0.015:
        return
    side = rows[0][1]["side"]
    # Sweep the unknown contact time one exposure in either direction.
    candidates = np.linspace(times[idx - 1], times[idx + 1], 41)
    dt = times[None, :] - candidates[:, None]
    travel = -np.expm1(-DRAG * dt) / DRAG
    k, n = dt.shape
    # For each contact time the unknown state is [x, y, vx, vy, vz_in,
    # vz_out] at contact. The arcs share a horizontal velocity apart from
    # nominal tangential loss. Known height and gravity go on the RHS.
    path = np.zeros((k, n, 3, 6))
    path[:, :, 0, 0] = path[:, :, 1, 1] = 1.0
    path[:, :, 0, 2] = path[:, :, 1, 3] = np.where(dt <= 0, travel, 0.90 * travel)
    path[:, :, 2, 4] = np.minimum(travel, 0.0)
    path[:, :, 2, 5] = np.maximum(travel, 0.0)
    source = np.broadcast_to(origins, (k, n, 3)).copy()
    source[:, :, 2] += G * (dt - travel) / DRAG - RADIUS
    # Orthogonal projection removes the distance along each measured ray.
    # The second pass rescales angular error using the first pass distances.
    projected = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    basis = (projected @ path).reshape(k, -1, 6)
    target = (projected @ source[:, :, :, None]).reshape(k, -1, 1)
    scale = np.broadcast_to(np.maximum(0.003, noise * 5.0), (k, n))
    for _ in range(2):
        weights = 1.0 / np.repeat(scale, 3, axis=1)[:, :, None]
        a = basis * weights
        b = target * weights
        at = a.transpose(0, 2, 1)
        normal = at @ a
        # Weak velocity priors only to limit the unobservable radial component
        # on nearly straight-in flights. Vertical restitution is not fixed.
        prior = np.array([0.0, 0.0, 0.0, 0.0, 0.72, 1.0]) / 1.35
        normal += np.outer(prior, prior) + np.diag([0, 0, 1 / 400, 1 / 400, 0, 0])
        try:
            state = np.linalg.solve(normal, at @ b)
        except np.linalg.LinAlgError:
            return
        pos = (path @ state[:, None, :, :])[:, :, :, 0] - source
        lengths = (pos * directions).sum(axis=-1)
        scale = np.maximum(0.003, lengths * noise)
    resid = np.linalg.norm(pos - lengths[:, :, None] * directions, axis=-1) / scale
    x, y, vx, vy, down, up = state[:, :, 0].T
    loss = (
        np.sum(resid**2, axis=-1)
        + (vx**2 + vy**2) / 400
        + ((up + 0.72 * down) / 1.35) ** 2
    )
    h = np.argmin(loss)
    h = np.argmin(loss)
    xyz = pos[h] + origins
    if not (
        0 < x[h] * side <= 10.05
        and abs(y[h]) <= 5.05
        and 1.5 < -down[h] < 25
        and 0.65 < up[h] < 18
        and 0.40 < -up[h] / down[h] < 0.87
        and hypot(vx[h], vy[h]) < 35
        and np.min(lengths[h]) > 0.08
        and np.max(resid[h]) < 3
        and loss[h] / (2 * n - 7) < 1.8
        and np.min(xyz[:, 0] * side) > 0.04
        and np.max(abs(xyz[:, 0])) <= 10.15
        and np.max(abs(xyz[:, 1])) <= 5.15
        and np.min(xyz[:, 2]) > 0.01
        and np.max(xyz[:, 2]) < 7.0
    ):
        return
    # A shorter cut must not hide an inferred flight through a wall
    # while the lens still sees the same outbound arc.
    dt_last = latest - candidates[h]
    run = -0.9 * np.expm1(-DRAG * dt_last) / DRAG
    if abs(x[h] + run * vx[h]) > 10.0 or abs(y[h] + run * vy[h]) > 5.0:
        return
    try:
        cov = np.linalg.inv(normal[h])
    except np.linalg.LinAlgError:
        return
    # A lower racket stroke can mimic a bounce. At fixed contact time and
    # angular weighting the solution is affine in height. Test alternatives
    # with the plane raised and rescale the errors to their own distances.
    unit = projected[:, :, 2].reshape(1, -1, 1) * weights
    direction = np.linalg.solve(normal, -(at @ unit))
    change = (path @ direction[:, None, :, :])[:, :, :, 0]
    change[:, :, 2] += 1.0
    alt_loss = []
    for lift in (0.18, 0.32):
        other = pos + change * lift
        scale2 = (other * directions).sum(axis=-1)
        residual2 = np.linalg.norm(
            other - scale2[:, :, None] * directions, axis=-1
        ) / np.maximum(0.003, scale2 * noise)
        alt_loss.append(np.min(np.sum(residual2**2, axis=-1)))
    gap = min(alt_loss) - np.sum(resid[h] ** 2)
    dx = path[h, :, 0, :]
    var = np.sum((dx @ cov) * dx, axis=1)
    # Profile uncertainty from sampling the unobserved instant of impact.
    depths = pos[:, :, 0]
    spread = np.ptp(depths[loss <= loss[h] + 2.0], axis=0) / 2.0
    sigma = np.sqrt(
        np.maximum(0.0, var) * max(1.0, loss[h] / (2 * n - 7)) + spread**2 + 0.05**2
    )
    return float(candidates[h]), xyz, sigma, gap


def _turn(rows, idx):
    q = rows[idx]
    if not -0.85 <= q[2] <= -0.045:
        return False
    if q[2] != min(r[2] for r in rows):
        return False
    if len(rows) < 8 or min(idx, len(rows) - 1 - idx) < 2:
        return False
    scale = (q[1]["origin"][2] - RADIUS) / -q[2]
    if scale > 15 or min(q[0] - rows[0][0], rows[-1][0] - q[0]) < 0.08 - EPS:
        return False
    dl = (rows[0][2] - q[2]) * scale / (q[0] - rows[0][0])
    dr = (rows[-1][2] - q[2]) * scale / (rows[-1][0] - q[0])
    return 0.85 < dl < 35 and 0.6 < dr < 25


class FloorRange:
    """Process one lens at a time, ignoring all other lenses from the outset."""

    def __init__(self, camera):
        if camera not in ("1:0", "1:1", "-1:0", "-1:1"):
            raise ValueError("Expected a net camera")
        self.camera = camera
        self.side = int(camera.split(":")[0])
        self.history = deque()
        self.check = RangeTracker()
        self.last = self.ready = self.used = self.processed = -np.inf

    def push(self, frame):
        """Return zero or more previously unpublished positions in capture order.

        One call is required for every frame, including empty exposures. A
        result belongs to t but can only be used at or after readyAt, when
        at least 160 ms of camera time has elapsed since the low turn.
        """
        t, ready = frame["t"], frame["readyAt"]
        if not (
            isfinite(t)
            and t >= 0
            and self.last < t <= ready <= t + 0.361
            and self.ready <= ready
        ):
            raise ValueError("Invalid exposure clock")
        rays = [r for r in frame["candidates"] if r["camera"] == self.camera]
        self.check._check(rays, t, ready)
        self.last, self.ready = t, ready
        if len(rays) > 1:
            self.history.clear()
            return []
        if rays:
            r = rays[0]
            x, y, z = r["direction"]
            if (
                r["side"] != self.side
                or rig_input.height_error(r["origin"][2])
                or abs(hypot(x, y, z) - 1) > 0.001
            ):
                raise ValueError("Invalid lens or bearing")
            if x * self.side <= 0:
                self.history.clear()
                return []
            if self.history and t - self.history[-1][0] > GAP + EPS:
                self.history.clear()
            self.history.append((t, r, z / hypot(x, y)))
        while self.history and t - self.history[0][0] > BEFORE + AFTER + GAP + EPS:
            self.history.popleft()
        for at, _, slope in self.history:
            if at <= self.processed or t - at < AFTER - EPS:
                continue
            self.processed = at
            if at <= self.used or slope > -0.045:
                continue
            for before, after in ((BEFORE, 0.18), (0.17, 0.14), (0.14, 0.14)):
                rows = [
                    v
                    for v in self.history
                    if at - before - EPS <= v[0] <= at + after + EPS
                ]
                idx = sum(v[0] < at for v in rows)
                if not _turn(rows, idx):
                    continue
                result = _fit(rows, idx, self.history[-1][0])
                if result is not None:
                    break
            else:
                continue
            bounce, xyz, sigma, gap = result
            records = []
            for (stamp, ray, _), point, error in zip(rows, xyz, sigma, strict=True):
                depth = self.side * point[0]
                if stamp <= self.used or error > min(0.70, 0.15 * depth + 0.13):
                    continue
                records.append(
                    {
                        "t": stamp,
                        "side": self.side,
                        "camera": self.camera,
                        "readyAt": ready,
                        "method": "floor_arc",
                        "depth": float(depth),
                        "lateral": float(point[1]),
                        "height": float(point[2]),
                        "sigma": float(error),
                        "bounceAt": bounce,
                        "floorMargin": float(gap),
                        "supportIds": [
                            v[1]["observationId"] for v in rows if v[0] != stamp
                        ],
                        "observationId": ray["observationId"],
                        "observed": False,
                        "scoreEligible": False,
                    }
                )
            self.used = t
            return records
        return []


def forecast(optical, camera):
    tracker = FloorRange(camera)
    with Path(optical).open() as stream:
        header = json.loads(next(stream))
        if (
            set(header) != HEADER
            or header["fps"] not in (30, 50)
            or header["schema"] != "swoosh-rays-v1"
            or header["mountSide"] != 1
            or not rig_input.valid_clock(header)
            or not header["start"] >= 0
        ):
            raise ValueError("Invalid header")
        for i, frame in enumerate(map(json.loads, stream)):
            if (
                set(frame) - {"t", "readyAt", "candidates", "players"}
                or not abs(frame["t"] - header["start"] - i / header["fps"]) < 1e-6
            ):
                raise ValueError("Invalid packet")
            yield from tracker.push(frame)
