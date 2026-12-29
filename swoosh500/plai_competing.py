"""Recover an interrupted, measured source flight next to a second slow ball."""

from math import hypot

import numpy as np

from .plai_flash_scene import physical, project


def _paths(frames):
    """Grow individual hypotheses without selecting a winner per exposure."""
    rows = [
        [(i, x, y, c) for x, y, c in row if c >= 0.25] for i, row in enumerate(frames)
    ]
    for i, row in enumerate(rows[:-15]):
        for a in row:
            if a[3] < 0.5:
                continue
            for b in rows[i + 1]:
                vx, vy = b[1] - a[1], b[2] - a[2]
                if not 4 < hypot(vx, vy) < 59 or b[3] < 0.45:
                    continue
                path = [a, b]
                for j in range(i + 2, min(i + 26, len(rows))):
                    k, x, y, _ = path[-1]
                    dt = j - k
                    if dt > 4:
                        break
                    tol = 1.3 + 0.23 * hypot(vx, vy) + 0.47 * (dt - 1)
                    found = []
                    for r in rows[j]:
                        ux, uy = (r[1] - x) / dt, (r[2] - y) / dt
                        err = hypot(ux - vx, uy - vy)
                        if ux * vx + uy * vy > 0 and err < tol:
                            found.append((err / tol - 0.3 * r[3], r, ux, uy))
                    if found:
                        _, r, vx, vy = min(found)
                        path.append(r)
                if len(path) >= 15 and np.mean([p[3] for p in path]) > 0.55:
                    yield path


G = np.array([0.0, 0.0, 4.905])


def flight(cam, ids, xy):
    """Fit only observed bearings, allowing a short occlusion within a long arc.

    Minimise transverse distance to each camera ray with inverse-range
    weighting. Two components per sample constrain a common initial position
    and velocity. Scale sensitivity uses a 0.6 pixel centre uncertainty.
    """
    if (
        len(ids) < 15
        or len(ids) != len(xy)
        or ids[-1] - ids[0] > 25
        or not np.all((0 < np.diff(ids)) & (np.diff(ids) <= 4))
    ):
        return
    t = (ids - ids.mean()) / 30
    rays = np.c_[cam.rays(xy), np.ones(len(ids))] @ cam.rotation
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    transverse = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    design = np.concatenate([transverse, t[:, None, None] * transverse], axis=2)
    fall = t[:, None] ** 2 * G
    target = np.einsum("ijk,ik->ij", transverse, fall)
    distance = np.ones(len(t))
    for _ in range(2):
        weighted = (design / distance[:, None, None]).reshape(-1, 6)
        state, _, rank, _ = np.linalg.lstsq(
            weighted, (target / distance[:, None]).ravel(), rcond=None
        )
        if rank != 6:
            return
        model = state[:3] + t[:, None] * state[3:] - fall
        distance = np.sum(model * rays, axis=1)
        if not np.all((distance > 1) & (distance < 25)):
            return
    xyz = cam.center + rays * distance[:, None]
    predicted = cam.center + model
    if not (physical(xyz) and physical(predicted) and np.linalg.norm(state[3:]) < 36):
        return
    err = np.linalg.norm(project(cam, predicted) - xy, axis=1)
    rms = np.sqrt(np.mean(err**2))
    if (
        rms > 0.75
        or err.max() > 2
        or np.max(np.linalg.norm(project(cam, xyz) - xy, axis=1)) >= 0.1
    ):
        return
    inv = np.linalg.pinv(weighted)
    leverage = rays @ inv[:3] + t[:, None] * (rays @ inv[3:])
    sigma = max(0.6, rms) / cam.f * np.linalg.norm(leverage, axis=1)
    if sigma.max() < 0.5 and np.max(sigma / distance) < 0.1:
        return xyz, rms, sigma.max()


def _arc(ids, xyz, origin):
    """Express two measured arcs in the same gravity-corrected coordinates."""
    t = (ids - origin) / 30
    lifted = xyz + t[:, None] ** 2 * G
    o, v = np.linalg.lstsq(np.c_[np.ones_like(t), t], lifted, rcond=None)[0]
    if np.linalg.norm(lifted - o - t[:, None] * v, axis=1).max() < 0.055:
        return o, v


def _return(cam, frames, base, tags, people, ids, xyz):
    """A crossing alone could be a pass. Require a matched return near a player."""
    end = ids[-1]
    a = next(
        (
            j
            for j in range(end + 1, min(end + 16, len(base) - 11))
            if tags[j] is not None and tags[j] != "bearing_with_depth_prior"
        ),
        None,
    )
    if a is None or any(q != "gravity_anchor" for q in tags[a : a + 12]):
        return
    incoming = _arc(ids, xyz, end)
    response = _arc(np.arange(a, a + 12), base[a : a + 12], end)
    if incoming is None or response is None:
        return
    o, v = response
    if incoming[1][1] * v[1] >= 0 or abs(v[1]) < 5:
        return
    # Gravity cancels in the difference. Closest approach must be a
    # plausible racket contact before the first measured return.
    d, w = np.subtract(incoming, response)
    dt = -(d @ w) / (w @ w)
    contact = o + v * dt - G * dt**2
    if not (
        0 <= dt <= min(0.14, (a - end) / 30)
        and np.linalg.norm(d + w * dt) < 0.4
        and 0.15 < contact[2] < 2.8
    ):
        return
    if not any(
        np.linalg.norm(contact[:2] - p) < 1.45
        for t, feet in people
        if abs(t - end / 30 - dt) < 0.12
        for p in feet
    ):
        return
    # Match real dots backwards to the independently anchored return.
    support = {}
    for j in range(a - 1, end, -1):
        h = (j - end) / 30
        if h <= dt:
            break
        q = o + v * h - G * h * h
        if not physical(q[None, :]):
            break
        u, w = project(cam, q[None, :])[0]
        near = [
            (x, y) for x, y, c in frames[j] if c >= 0.35 and hypot(x - u, y - w) < 3.5
        ]
        if len(near) != 1:
            break
        ray = np.r_[cam.rays(np.array(near))[0], 1.0] @ cam.rotation
        p = cam.center + ray * ((q - cam.center) @ ray) / (ray @ ray)
        if (
            np.linalg.norm(p - q) > 0.11
            or np.linalg.norm(project(cam, p[None, :])[0] - near[0]) >= 0.1
        ):
            break
        if tags[j] is not None:
            if np.linalg.norm(base[j] - p) > 0.12:
                return
        else:
            support[j] = p
    if (
        len(support) >= 4
        and min(support) - end - dt * 30 < 5
        and not any(tags[end + 1 : min(support)])
        and (support[min(support)][1] - 10) * (base[a + 11, 1] - 10) < 0
    ):
        return support


def _proposals(cam, frames, base, tags, people):
    for path in _paths(frames):
        while path and path[-1][3] < 0.4:
            path.pop()
        if len(path) < 15:
            continue
        ids = np.array([p[0] for p in path])
        start, end = ids[0], ids[-1]
        old = np.flatnonzero(np.isfinite(base[start : end + 1, 0])) + start
        if (
            len(old) < 4
            or np.max(np.diff(old)) > 2
            or not np.isin(old, ids).all()
            or any(tags[i] != "bearing_with_depth_prior" for i in old)
        ):
            continue
        # Preserve fast, high, and net-crossing priors. A stationary object
        # or a slow bounce on one side cannot establish a competing return.
        prev = base[old]
        if (
            prev[:, 2].max() > 0.8
            or np.any((prev[:, 1] - 10) * (prev[0, 1] - 10) <= 0)
            or np.any(
                np.linalg.norm(np.diff(prev, axis=0), axis=1) * 30 > 6 * np.diff(old)
            )
        ):
            continue
        xy = np.array([r[1:3] for r in path])
        if (
            np.min(
                np.linalg.norm(
                    project(cam, prev) - xy[np.searchsorted(ids, old)], axis=1
                )
            )
            < 15
        ):
            continue
        sol = flight(cam, ids, xy)
        if sol is None:
            continue
        xyz, _, _ = sol
        if abs(xyz[-1, 1] - xyz[0, 1]) < 7 or (xyz[0, 1] - 10) * (xyz[-1, 1] - 10) >= 0:
            continue
        if not any(
            np.linalg.norm(xyz[0, :2] - p) < 1.65
            for t, feet in people
            if abs(t - start / 30) < 0.12
            for p in feet
        ):
            continue
        ret = _return(cam, frames, base, tags, people, ids, xyz)
        if ret is None:
            continue
        edits = {**dict(zip(ids, xyz)), **ret}
        if not physical(np.array([edits[j] for j in sorted(edits)])):
            continue
        yield edits, old


def refine(cam, scene, frames, people):
    """Offline source hypotheses only. Return displaced spots for multi-ball tests."""
    current = scene["positions"]
    tags = scene["provenance"]
    if (
        len(current) != len(frames)
        or len(current) != len(tags)
        or any(abs(t - i / 30) > 0.0001 for i, (t, _) in enumerate(current))
    ):
        raise ValueError("Expected matching native 30 Hz exposures")
    base = np.array([p if p is not None else [np.nan] * 3 for _, p in current])
    choices = list(_proposals(cam, frames, base, tags, people))
    extra = {}
    used = set()
    for edits, old in sorted(choices, key=lambda q: -len(q[0])):
        if used.intersection(edits):
            continue
        if any(
            np.linalg.norm(edits[i] - other[i]) > 0.5
            for other, _ in choices
            for i in edits.keys() & other.keys()
        ):
            continue
        earliest = min(edits)
        if any(
            np.linalg.norm(edits[earliest] - base[j]) > 1.3 * (earliest - j)
            for j in range(max(0, earliest - 5), earliest)
            if np.isfinite(base[j, 0])
        ):
            continue
        for i in old:
            extra[int(i)] = current[i][1]
        for i, p in edits.items():
            current[i][1] = p.tolist()
            tags[i] = "competing_bearing"
        used.update(edits)
    if used:
        count = scene["coverage"]
        count["renderedPositions"] += len(used) - len(extra)
        count["estimatedDepths"] += len(used) - len(extra)
        count["competingBearings"] = len(used)
        count["displacedPriors"] = len(extra)
    return extra
