"""Recover measured source rays near broken flights in an offline digital twin.

An extrapolation is only a search window. The reconstructed centre must lie
on a unique observed pixel ray. A turn at a wall or the floor requires two
measurements after the turn. No scoring decisions or absolute times enter.
"""

import itertools
import math

import numpy as np

from .plai_flash_scene import physical, project
from .plai_ground_arc import stable_joins
from .plai_measured_gap import FALL, fit_edge

FPS = 30
LIMIT = 8


def _path(start, velocity, sign, count):
    """Advance a short ballistic path, with at most one simple reflection.

    Reverse-time recovery stops at an impact. Unknown energy loss makes
    inverse bounces ambiguous. Absorb the ball at corners and at the mesh.
    """
    dt = 1 / FPS
    g = -2 * FALL
    p = start
    v = sign * velocity
    surface = None
    for step in range(1, count + 1):
        q = p + dt * v - FALL * dt**2
        across = [
            (axis, edge)
            for axis, width in enumerate((10, 20, 8))
            for edge in (0.034, width - 0.034)
            if (q[axis] - edge) * (p[axis] - edge) <= 0 and p[axis] != q[axis]
        ]
        if across:
            if surface or sign < 0 or len(across) != 1:
                return
            axis, edge = across[0]
            if axis == 2:
                if edge > 0.1 or v[2] >= 0:
                    return
                # Stable positive root of z + vz*t - g*t^2/2 = radius.
                drop = p[2] - edge
                if drop <= 0:
                    return
                tau = 2 * drop / (math.sqrt(v[2] ** 2 + 19.62 * drop) - v[2])
            else:
                tau = (edge - p[axis]) / v[axis]
            if not 0 < tau <= dt:
                return
            hit = p + v * tau - FALL * tau**2
            if (axis < 2 and hit[2] > 3) or (axis == 0 and 4 < hit[1] < 16):
                return
            if not physical(np.stack([p, hit])):
                return
            surface = ("side", "rear", "floor")[axis]
            v = (v + g * tau) * 0.92
            v[axis] *= -0.78
            dt2 = dt - tau
            q = hit + v * dt2 - FALL * dt2**2
            v = v + g * dt2
        else:
            v = v + g * dt
        if not physical(np.stack([p, q])) or q[2] > 7:
            return
        yield step, q, surface
        p = q


def _source(cam, spots, model, radius):
    """Reject ties, masked pixels and imprecise bearings in either scale."""
    if (model - cam.center) @ cam.rotation[2] <= 0:
        return
    u, v = project(cam, model[None, :])[0]
    nearby = [
        (x, y, c)
        for x, y, c in spots
        if c >= 0.115 and math.hypot(x - u, y - v) <= radius + 2
    ]
    if len(nearby) != 1:
        return
    x, y, c = nearby[0]
    err = math.hypot(x - u, y - v)
    if (
        not 0.115 <= c <= 1
        or not (0 <= x < 960 and 0 <= y < 540)
        or (x < 337 and y < 153)
        or (x >= 623 and y < 83)
        or err > radius
    ):
        return
    xy = np.array([[x, y]])
    ray = np.r_[cam.rays(xy)[0], 1.0] @ cam.rotation
    q = cam.center + ray * ((model - cam.center) @ ray) / (ray @ ray)
    if (
        not physical(q[None, :])
        or np.linalg.norm(q - model) > 0.095
        or np.linalg.norm(project(cam, q[None, :]) - xy) > 0.1
    ):
        return
    return q, (x, y, float(c), float(err))


def _edge(cam, p, spots, start, sign, span):
    fit = fit_edge(p, start, sign)
    if fit is None:
        return {}
    velocity, short, n = fit
    if np.linalg.norm(velocity - short) > 0.7:
        return {}
    anchors = start - sign * np.arange(n)
    if np.any((p[anchors] - cam.center) @ cam.rotation[2] <= 0):
        return {}
    uv = project(cam, p[anchors])
    if any(
        not any(
            0.115 <= c <= 1 and math.hypot(x - u, y - v) < 0.1 for x, y, c in spots[k]
        )
        for k, (u, v) in zip(anchors, uv)
    ):
        return {}
    movement = (uv[0] - uv[2]) / 2
    if not 2.5 <= np.linalg.norm(movement) <= 62:
        return {}
    found = {}
    last = 0
    prev = p[start]
    for step, q, surface in _path(p[start], velocity, sign, min(span, LIMIT)):
        if step - last > 3:
            break
        i = start + sign * step
        hit = _source(cam, spots[i], q, min(4.5, 2.5 + 0.35 * step))
        if hit is None:
            continue
        pos, detail = hit
        if not physical(np.stack([prev, pos])):
            break
        if np.linalg.norm(pos - prev) / ((step - last) / FPS) > 34:
            break
        found[int(i)] = (pos, surface or "flight", detail)
        prev = pos
        last = step
    # A lone post-contact flash cannot establish the turn. The same applies
    # to an ambiguous streak on the background of a racket or a person.
    turns = [i for i, (_, kind, _) in found.items() if kind != "flight"]
    if len(turns) < 2 or not any(found[i][2][2] >= 0.35 for i in turns):
        for i in turns:
            del found[i]
        turns.clear()
    if len(found) < 2 or max(r[2][2] for r in found.values()) < 0.35:
        return {}
    if n == 3 and len(found) < 3:
        return {}
    # Compare motion in image space as well as range. A consistent
    # position offset can indicate a time-shifted ball or a static logo.
    xs = np.array([r[2][:2] for r in found.values()])
    if (
        np.linalg.norm(xs[-1] - xs[0]) < 3
        or np.mean([r[2][3] for r in found.values()]) > 2
    ):
        return {}
    if not turns and np.any(np.diff(np.vstack([uv[0], xs]), axis=0) @ movement <= 0):
        return {}
    return found


def collect(cam, p, spots):
    ids = np.flatnonzero(np.isfinite(p).all(axis=1))
    groups = []
    for a, b in itertools.pairwise(ids):
        if b - a <= 2:
            continue
        f = _edge(cam, p, spots, a, 1, b - a - 1)
        r = _edge(cam, p, spots, b, -1, b - a - 1)
        # Reject the entire incompatible track, even its unopposed part.
        if any(np.linalg.norm(f[i][0] - r[i][0]) > 0.2 for i in f.keys() & r.keys()):
            continue
        for i in f.keys() & r.keys():
            if f[i][2][:2] != r[i][2][:2]:
                break
        else:
            if f or r:
                groups.append(r | f)
    # A neighbour rejection removes that group. Iterate until newly
    # adjacent edges have also been checked.
    times = np.arange(len(p)) / FPS
    while groups:
        rows = {i: r for group in groups for i, r in group.items()}
        kept = stable_joins(times, p, {i: r[0] for i, r in rows.items()})
        if len(kept) == len(rows):
            return rows
        groups = [group for group in groups if group.keys() <= kept.keys()]
    return {}


def refine(cam, scene, spots):
    if (
        scene.get("offline") is not True
        or scene.get("synthetic") is not True
        or scene.get("scoreEligible") is not False
        or scene.get("physicalCapture") is not False
        or "observedTailRays" in scene["coverage"]
    ):
        raise ValueError("Expected an offline unrefined synthetic scene")
    positions = scene["positions"]
    tags = scene["provenance"]
    if (
        not positions
        or len(positions) != len(tags)
        or len(tags) != len(spots)
        or any(
            not abs(i / FPS - t) < 1.0e-6
            or (q is None) != (tags[i] is None)
            or (q is not None and (len(q) != 3 or not np.isfinite(q).all()))
            for i, (t, q) in enumerate(positions)
        )
    ):
        raise ValueError("Inconsistent native frames")
    p = np.asarray([q if q is not None else [np.nan] * 3 for _, q in positions], float)
    rows = collect(cam, p, spots)
    for i, (q, kind, _) in rows.items():
        positions[i][1] = q.tolist()
        tags[i] = "observed_tail_" + kind
    count = scene["coverage"]
    count["observedTailRays"] = len(rows)
    count["estimatedDepths"] += len(rows)
    count["renderedPositions"] += len(rows)
    return rows
