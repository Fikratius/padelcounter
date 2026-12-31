"""Offline recovery of measured rays between two nearby flight segments."""

from math import hypot

import numpy as np

from .plai_flash_scene import physical, project
from .plai_ground_arc import stable_joins
from .plai_measured_gap import FALL, match


def _proposals(cam, p, spots):
    """Use one gravity path for two endpoints and independently test both flanks."""
    ids = np.flatnonzero(np.isfinite(p).all(axis=1))
    for j in np.flatnonzero((np.diff(ids) > 1) & (np.diff(ids) <= 9)):
        if j == 0 or j + 2 >= len(ids):
            continue
        left, a, b, right = ids[j - 1 : j + 3]
        if max(a - left, right - b) > 3 or not physical(p[[left, a, b, right]]):
            continue
        h = (b - a) / 30
        v = (p[b] - p[a]) / h + FALL * h
        if not (1.25 < np.linalg.norm(v[:2]) and np.linalg.norm(v) < 31):
            continue
        # The adjacent exposures can be sparse. Both secants must follow
        # the same motion in metres AND in the camera image.
        ta, tb = (left - a) / 30, (right - b) / 30
        flank = np.stack(
            (
                p[a] + v * ta - FALL * ta**2,
                p[b] + (v - 2 * h * FALL) * tb - FALL * tb**2,
            )
        )
        error = np.linalg.norm(flank - p[[left, right]], axis=1)
        if (
            error.max() > 0.145
            or max(error / [-ta, tb]) > 2.8
            or np.any((flank - cam.center) @ cam.rotation[2] <= 0)
        ):
            continue
        uv = project(cam, p[[left, a, b, right]])
        # A previous fitted or extrapolated point is not independent support.
        # Require a matching detection for each of the four existing rays.
        if any(
            not any(
                0.115 <= c <= 1 and hypot(x - u, y - w) < 0.1 for x, y, c in spots[k]
            )
            for k, (u, w) in zip((left, a, b, right), uv)
        ):
            continue
        delta = (uv[2] - uv[1]) / (b - a)
        if (
            not 1.0 <= np.linalg.norm(delta) <= 62
            or (uv[1] - uv[0]) @ delta <= 0
            or (uv[3] - uv[2]) @ delta <= 0
            or np.linalg.norm(project(cam, flank) - uv[[0, 3]], axis=1).max() > 3.5
        ):
            continue
        group = {}
        for i in range(a + 1, b):
            t = (i - a) / 30
            hit = match(cam, spots[i], p[a] + v * t - FALL * t**2)
            if hit is None:
                continue
            q, detail = hit
            if (
                detail[2] < 0.30
                or detail[3] > 2
                or not physical(np.stack([p[a], q, p[b]]))
            ):
                continue
            group[i] = q, "bridge", detail
        # A lone appearance match can occur by chance. Sparse flanks require
        # at least two fresh detections, even when only one tick is absent.
        if len(group) < 2 or max(np.diff([a, *group, b])) > 3:
            continue
        # Reject a stationary or reversing spot even inside the search tube.
        path = [uv[1], *(row[2][:2] for row in group.values()), uv[2]]
        if np.all(np.diff(path, axis=0) @ delta > 0):
            yield group


def refine(cam, scene, spots):
    """Add only new measured bearings, once. Never expose a score or alter an anchor."""
    positions, tags, count = scene["positions"], scene["provenance"], scene["coverage"]
    if (
        scene.get("offline") is not True
        or scene.get("synthetic") is not True
        or scene.get("physicalCapture") is not False
        or scene.get("scoreEligible") is not False
        or "observedBridgeRays" in count
    ):
        raise ValueError("Expected unmodified offline synthetic scene")
    if (
        not len(positions)
        or len(positions) != len(tags)
        or len(spots) != len(tags)
        or any(
            not abs(i / 30 - t) < 1e-6
            or (q is None) != (tags[i] is None)
            or (q is not None and not np.isfinite(q).all())
            for i, (t, q) in enumerate(positions)
        )
    ):
        raise ValueError("Inconsistent clocks, tags or positions")
    p = np.array([q if q is not None else [np.nan] * 3 for _, q in positions], float)
    if p.shape != (len(tags), 3):
        raise ValueError("Expected 3D positions")
    groups = list(_proposals(cam, p, spots))
    # Drop a bridge intact if a join fails, then recheck newly exposed joins.
    while groups:
        rows = {i: row for group in groups for i, row in group.items()}
        keep = stable_joins(
            np.arange(len(p)) / 30, p, {i: row[0] for i, row in rows.items()}
        )
        if len(keep) == len(rows):
            break
        groups = [g for g in groups if g.keys() <= keep.keys()]
    else:
        rows = {}
    for i, (q, _, _) in rows.items():
        positions[i][1] = q.tolist()
        tags[i] = "observed_bridge"
    count["observedBridgeRays"] = len(rows)
    count["estimatedDepths"] += len(rows)
    count["renderedPositions"] += len(rows)
    return rows
