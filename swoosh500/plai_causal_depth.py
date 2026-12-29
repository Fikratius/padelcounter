"""Causal hypotheses for monocular measurements on either half-court.

A past stereo pair can anchor metric scale. With a single lens alone, the
scale comes from measurable curvature under gravity. We fit short sequences
ending at a measured ray, without creating frames, amending a prior output,
or inferring a wall or ground contact. Units are metres and seconds.
Positive depth is absolute distance to the net. Velocity uses signed net
coordinates (court length, lateral, up), independent of the camera side.
"""

import json
from collections import Counter, deque
from math import hypot, isfinite
from pathlib import Path

import numpy as np

from . import rig_input
from .plai_depth_conflict import GravityConflict
from .plai_ray_range import RangeTracker
from .plai_rig_bounce import sample
from .plai_rig_judge import HEADER, write

DRAG = 0.22
G = 9.81


def _fit(history):
    now = history[-1][0]
    rays = [r for _, group in history for r in group]
    anchored = len(rays) > len(history)
    signs = np.array([r["side"] for r in rays])
    crossed = signs[0] != signs[-1]
    if not anchored and now - history[0][0] < 0.28:
        return
    side = rays[-1]["side"]
    dt = np.array([t - now for t, group in history for _ in group])
    travel = -np.expm1(-DRAG * dt) / DRAG
    origins = np.array([r["origin"] for r in rays], float)
    directions = np.array([r["direction"] for r in rays], float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    noise = np.array([r["angularSigma"] for r in rays], float)
    if np.max(noise) > 0.015:
        return
    # p(t) = p(0) + v(0) * travel - g * (dt - travel) / drag.
    origins[:, 2] += G * (dt - travel) / DRAG
    projector = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    design = np.concatenate(
        (projector, travel[:, None, None] * projector), axis=2
    ).reshape(-1, 6)
    b = (projector @ origins[:, :, None]).ravel()
    distance = 4.0
    for _ in range(2):
        scale = np.maximum(0.003, noise * distance)
        w = np.repeat(1 / scale, 3)
        a = design * w[:, None]
        normal = a.T @ a
        try:
            state = np.linalg.solve(normal, a.T @ (b * w))
        except np.linalg.LinAlgError:
            return
        position, velocity = state[:3], state[3:]
        delta = position + travel[:, None] * velocity - origins
        distance = (delta * directions).sum(axis=1)
        if (
            distance.min() < 0.08
            or distance.max() > 15.0
            or np.linalg.norm(velocity) > 43
        ):
            return
    residual = np.linalg.norm(delta - distance[:, None] * directions, axis=1) / scale
    chi = (residual @ residual) / (2 * len(rays) - 6)
    if chi > 2.2 or residual.max() > 3.5 or residual[-1] > 2.5:
        return
    try:
        cov = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return
    if not np.all(np.diag(cov) > 0):
        return
    # A local fit scale, not an empirical guarantee of accuracy.
    sigma = np.sqrt(np.max(np.diag(cov)[:3]) * max(1.0, chi) + 0.05**2)
    x, y, z = position
    depth = side * x
    if not (
        0.07 <= depth <= 10
        and abs(y) <= 5
        and 0.03 <= z <= 7
        and sigma < min(0.85, 0.12 * depth + 0.08)
    ):
        return
    trace = position + travel[:, None] * velocity
    trace[:, 2] -= G * (dt - travel) / DRAG
    if (
        np.min(trace[:, 0] * signs) < 0
        or max(abs(trace[:, 0])) > 10.15
        or max(abs(trace[:, 1])) > 5.1
        or np.min(trace[:, 2]) < -0.02
    ):
        return
    if crossed:
        # Require observations at two distinct ticks on both halves.
        if (
            min(len(set(dt[signs == side])), len(set(dt[signs != side]))) < 2
            or velocity[0] * side < 4
        ):
            return
        net_time = -x / velocity[0]
        if not 0 < 1 - DRAG * net_time:
            return
        dt_net = -np.log1p(-DRAG * net_time) / DRAG
        if not 0.91 < z + velocity[2] * net_time - G * (dt_net - net_time) / DRAG < 6.5:
            return
    return {
        "t": now,
        "side": side,
        "method": "crossed"
        if crossed
        else "stereo_history"
        if anchored
        else "gravity_only",
        "depth": float(depth),
        "lateral": float(y),
        "height": float(z),
        "sigma": float(sigma),
        "velocity": velocity.tolist(),
        "supportIds": [r["observationId"] for r in rays[:-1]],
        "observationId": rays[-1]["observationId"],
        "observed": False,
        "scoreEligible": False,
    }


class CausalDepth:
    def __init__(self):
        self.history = deque()
        self.last = -np.inf
        self.ready = -np.inf
        self.check = RangeTracker()
        self.conflict = GravityConflict()

    def push(self, frame):
        """Release at most one estimate. Previously emitted records are final."""
        t, ready, rays = frame["t"], frame["readyAt"], frame["candidates"]
        if not (
            isfinite(t)
            and t >= 0
            and self.last < t <= ready <= t + 0.361
            and self.ready <= ready
        ):
            raise ValueError("Invalid exposure clock")
        self.check._check(rays, t, ready)
        if any(
            r["camera"] not in (f"{r['side']}:0", f"{r['side']}:1")
            or rig_input.height_error(r["origin"][2])
            or abs(hypot(*r["direction"]) - 1) > 0.001
            for r in rays
        ):
            raise ValueError("Invalid quartet lens")
        self.last, self.ready = t, ready
        self.conflict.observe(t, rays)
        if not rays:
            return
        if (
            len(rays) > 2
            or not sample(t, rays)
            or any(r["direction"][0] * r["side"] <= 0 for r in rays)
        ):
            self.history.clear()
            return
        if self.history:
            gap = t - self.history[-1][0]
            half = self.history[-1][1][0]["side"]
            if rays[0]["side"] != half:
                if gap > 0.40:
                    self.history.clear()
                while self.history and self.history[0][1][0]["side"] != half:
                    self.history.popleft()
            elif gap > 0.13:
                self.history.clear()
        while self.history and t - self.history[0][0] > 0.77 + 1e-8:
            self.history.popleft()
        self.history.append((t, rays))
        if len(rays) != 1 or len(self.history) < 5:
            return
        tried = -1
        for width in (0.77, 0.48, 0.31, 0.20):
            recent = [v for v in self.history if t - v[0] <= width + 1e-8]
            if len(recent) < 5 or t - recent[0][0] < 0.12 - 1e-8:
                return
            if len(recent) == tried:
                continue
            tried = len(recent)
            result = _fit(recent)
            if result:
                if self.conflict.ambiguous(result, DRAG, G):
                    return
                return dict(result, readyAt=ready)


def forecast(optical):
    tracker = CausalDepth()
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
        for i, q in enumerate(map(json.loads, stream)):
            if (
                set(q) - {"t", "readyAt", "players", "candidates"}
                or not abs(q["t"] - header["start"] - i / header["fps"]) < 1e-6
            ):
                raise ValueError("Invalid quartet packet")
            record = tracker.push(q)
            if record:
                yield record


def write_journal(optical, output_path):
    """Write provisional ranges separately, leaving measured rays unchanged."""
    methods = Counter()

    def records():
        for record in forecast(optical):
            methods[record["method"]] += 1
            yield record

    digest = write(Path(output_path), records())
    return {
        "schema": "causal-depth-v1",
        "sha256": digest,
        "estimates": sum(methods.values()),
        "methods": dict(methods),
        "scoreEligible": False,
    }
