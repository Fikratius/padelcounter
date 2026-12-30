"""Offline only. Extend short flights on unique, measured native source spots.

No predicted centre is used as an input, no original position is overwritten.
"""

import itertools
import math

import numpy as np

from .plai_flash_scene import physical, project
from .plai_ground_arc import stable_joins

FALL = np.array([0.0, 0.0, 4.905])


def fit_edge(p, end, direction):
    """Use only contiguous original samples, in order starting at the edge."""
    ids = end - direction * np.arange(7)
    ids = ids[(ids >= 0) & (ids < len(p))]
    invalid = np.flatnonzero(~np.isfinite(p[ids]).all(axis=1))
    if invalid.size:
        ids = ids[: invalid[0]]
    if len(ids) < 3:
        return
    h = (ids - end) / 30
    delta = p[ids] - p[end] + h[:, None] ** 2 * FALL
    # Prefer a longer clean window. The 3-sample estimate is a second scale.
    short = (h[:3] @ delta[:3]) / (h[:3] @ h[:3])
    for n in range(len(ids), 2, -1):
        t = h[:n]
        v = t @ delta[:n] / (t @ t)
        residual = np.linalg.norm(delta[:n] - t[:, None] * v, axis=1)
        if (
            residual.max() <= 0.044
            and np.linalg.norm(short - v) < 0.85
            and 1.25 < np.linalg.norm(v[:2])
            and np.linalg.norm(v) < 31
        ):
            return v, short, n


def match(cam, spots, model):
    """Reject ties. Position lies on one actual source ray at model depth."""
    if not physical(model[None, :]) or model[2] < 0.10 or model[2] > 7:
        return
    if (model - cam.center) @ cam.rotation[2] <= 0:
        return
    u, v = project(cam, model[None, :])[0]
    nearby = [
        (x, y, c) for x, y, c in spots if c >= 0.115 and math.hypot(x - u, y - v) < 5
    ]
    if len(nearby) != 1:
        return
    x, y, c = nearby[0]
    err = math.hypot(x - u, y - v)
    if (
        not (0 <= x < 960 and 0 <= y < 540 and 0.20 <= c <= 1)
        or err > 3.0
        or (x < 337 and y < 153)
        or (x >= 623 and y < 83)
    ):
        return
    uv = np.array([[x, y]])
    ray = np.r_[cam.rays(uv)[0], 1.0] @ cam.rotation
    q = cam.center + ray * ((model - cam.center) @ ray) / (ray @ ray)
    if (
        np.linalg.norm(q - model) > 0.065
        or not physical(q[None, :])
        or q[2] < 0.10
        or np.linalg.norm(project(cam, q[None, :]) - uv) > 0.1
    ):
        return
    return q, (x, y, c, float(err))


def candidates(cam, p, spots):
    """Apply two-sided checks at short gaps and limited extrapolation on long ones."""
    if len(spots) != len(p):
        raise ValueError("Mismatched native clock")
    ix = np.flatnonzero(np.isfinite(p).all(axis=1))
    for a, b in itertools.pairwise(ix):
        if b <= a + 1:
            continue
        left, right = fit_edge(p, a, 1), fit_edge(p, b, -1)
        h = (b - a) / 30
        if b - a <= 8:
            if left is None or right is None:
                continue
            u, v = left[0], right[0]
            fwd = p[a] + u * h - FALL * h**2
            back = p[b] - v * h - FALL * h**2
            if (
                max(np.linalg.norm(fwd - p[b]), np.linalg.norm(back - p[a])) > 0.16
                or np.linalg.norm(u - 2 * FALL * h - v) > 1.6
            ):
                continue
            vel = (p[b] - p[a]) / h + FALL * h
            if np.linalg.norm(vel) > 32:
                continue
            steps = [(a, 1, vel, b - a - 1, "paired")]
        else:
            steps = []
            for i, step, fit in [(a, 1, left), (b, -1, right)]:
                if fit is None or fit[2] < 5:
                    continue
                vel, short, _ = fit
                if np.linalg.norm(vel - short) > 0.45:
                    continue
                steps.append((i, step, vel, 3, "edge"))
        for start, sign, velocity, extent, mode in steps:
            last = start
            for n in range(1, extent + 1):
                i = start + sign * n
                if mode == "edge" and abs(i - last) > 2:
                    break
                t = sign * n / 30
                model = p[start] + velocity * t - FALL * t**2
                if not physical(np.stack((p[start], model))):
                    break
                found = match(cam, spots[i], model)
                if found is None:
                    continue
                q, details = found
                # On a single edge, abstain around contacts and near the net plane.
                if mode == "edge" and (
                    details[2] < 0.30
                    or details[3] > 2.0
                    or abs(q[1] - 10) < 0.12
                    or q[2] < 0.18
                    or min(q[0], 10 - q[0], q[1], 20 - q[1]) < 0.18
                ):
                    break
                if not physical(np.stack((p[start], q))):
                    continue
                if mode == "paired" and not physical(np.stack((q, p[b]))):
                    continue
                yield int(i), q, mode, details
                last = i


def collect(cam, p, spots):
    proposed = {i: (q, mode, s) for i, q, mode, s in candidates(cam, p, spots)}
    times = np.arange(len(p)) / 30.0
    # Dropping a position changes which velocity jumps need checking.
    keep = stable_joins(times, p, {i: q for i, (q, _, _) in proposed.items()})
    return {i: proposed[i] for i in keep}


def refine(cam, scene, spots):
    """Amend an *offline copy* once and return a source-evidence record."""
    if (
        scene.get("offline") is not True
        or scene.get("synthetic") is not True
        or scene.get("scoreEligible") is not False
        or scene.get("physicalCapture") is not False
        or "measuredGapRays" in scene["coverage"]
    ):
        raise ValueError("Need original offline scene")
    positions = scene["positions"]
    tags = scene["provenance"]
    if (
        len(positions) != len(tags)
        or len(positions) != len(spots)
        or any(
            not abs(i / 30 - t) < 1e-6 or (tags[i] is None) != (q is None)
            for i, (t, q) in enumerate(positions)
        )
    ):
        raise ValueError("Inconsistent native clocks or tags")
    p = np.array(
        [q if q is not None else [np.nan] * 3 for _, q in positions], dtype=float
    )
    if (
        not len(p)
        or p.shape != (len(positions), 3)
        or any(q is not None and not np.isfinite(q).all() for _, q in positions)
    ):
        raise ValueError("Invalid positions")
    rows = collect(cam, p, spots)
    for i, (q, mode, _) in rows.items():
        positions[i][1] = q.tolist()
        tags[i] = "measured_gap_" + mode
    count = scene["coverage"]
    count["measuredGapRays"] = len(rows)
    count["estimatedDepths"] += len(rows)
    count["renderedPositions"] += len(rows)
    return rows
