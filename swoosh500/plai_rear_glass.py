"""Infer a possible rear-glass turn across a sparse sequence of camera rays.

No predicted center is fed back into a track. A ballistic shot or a racket
turn can resemble glass. Use these hypotheses only to review rally continuity.
"""

from collections import Counter
from itertools import pairwise
from statistics import median

FPS = 30
PLANE = 10 - 0.0325
WINDOW = 18
LOOKAHEAD = 5
RANGE_DELAY = 0.3


def _speed(arm):
    # Anchor both legs to the same wall. Suppress unstable ratios at the apex.
    if len(arm) < 3:
        return
    dt = [abs(t) for t, _ in arm]
    if min(dt) > 0.55 or max(dt) < 0.23:
        return
    # The constrained fit by itself could manufacture a turn in sparse
    # observations of a stationary ball. Demand independent signed motion.
    leg = sorted((abs(t), d) for t, d in arm)
    if not any(d1 - d2 > 0.35 and t2 - t1 > 0.055 for t1, d1 in leg for t2, d2 in leg):
        return
    estimates = [(PLANE - d) / abs(t) for t, d in arm if abs(t) > 0.09]
    if len(estimates) >= 2:
        return median(estimates)


def _project(rays, x):
    # Convert even the rays lacking a diameter estimate to in-plane coordinates.
    values = [
        (oy + (x - ox) * az, oz + (x - ox) * slope)
        for az, slope, ox, oy, oz, *_ in rays
    ]
    return tuple(map(median, zip(*values)))


def _fit(points, c):
    speeds = []
    for sign in (-1, 1):
        arm = [((i - c) / FPS, d) for i, (d, _) in points if d and (i - c) * sign >= 2]
        speed = _speed(arm)
        if speed is None:
            return
        speeds.append(speed)
    v, w = speeds
    if not 3 < v < 29 or not 0.23 * v < w < 1.08 * v:
        return
    coords = []
    errors = []
    for i, (distance, rays) in points:
        t = (i - c) / FPS
        x = PLANE - abs(t) * (v if t < 0 else w)
        if x < 0.8:
            return
        if distance:
            errors.append(abs(x - distance))
        coords.append((t, *_project(rays, x)))
    depth = median(errors)
    if depth > 0.30 or sum(e < 0.65 for e in errors) < 0.67 * len(errors):
        return

    # Do not demand unchanged tangent velocity through a subsequent side wall.
    left = [p for p in coords if p[0] < 0]
    right = [p for p in coords if p[0] > 0]
    while len(left) > 3 and any(abs(y) > 4.7 for _, y, _ in left[1:]):
        left.pop(0)
    while len(right) > 3 and any(abs(y) > 4.7 for _, y, _ in right[:-1]):
        right.pop()
    coords = left + [p for p in coords if not p[0]] + right
    # A single lateral velocity must explain the bearings on both legs,
    # including samples that could not be used for a monocular range.
    mt = sum(t for t, _, _ in coords) / len(coords)
    my = sum(y for _, y, _ in coords) / len(coords)
    vy = sum((t - mt) * (y - my) for t, y, _ in coords) / sum(
        (t - mt) ** 2 for t, _, _ in coords
    )
    y0 = my - mt * vy
    residuals = [abs(y - y0 - vy * t) for t, y, _ in coords]
    lateral = median(residuals)
    if lateral > 0.12 or max(residuals) > 0.5 or abs(y0) > 4.95 or abs(vy) > 16:
        return
    z0 = median(z for t, _, z in sorted(coords, key=lambda a: abs(a[0]))[:3])
    if not 0.04 < z0 < 3:
        return
    # Reject a discontinuity in height, but tolerate nearby ground rebounds.
    if any(
        abs(z1 - z2) > 24 * (t2 - t1) + 0.14
        for (t1, _, z1), (t2, _, z2) in pairwise(coords)
    ):
        return
    penalty = depth + 2 * lateral + 0.2 * abs(w / v - 0.66)
    if (depth > 0.22 and lateral > 0.025) or penalty > 0.28:
        return
    # Use the bracketing secant for vertical speed, with gravity correction.
    t1, _, z1 = left[-1]
    t2, _, z2 = right[0]
    vz = (z2 - z1) / (t2 - t1) + 4.905 * (t2 + t1)
    if abs(vz) > 18:
        return
    return penalty, y0, z0, v, vy, w, vz


def _points(tracks, rows):
    sides = {-1: {}, 1: {}}
    blocked = set()
    for row in rows:
        i = round(row["t"] * FPS)
        if row["readyAt"] > i / FPS + RANGE_DELAY + 1e-8:
            continue
        signs = {ray["side"] for ray in row["candidates"]}
        if len(signs) != 1:
            if signs:
                blocked.add(i)
            continue
        side = signs.pop()
        rays = []
        depths = []
        for ray in row["candidates"]:
            if ray.get("readyAt", row["readyAt"]) > i / FPS + RANGE_DELAY + 1e-8:
                continue
            x, y, z = ray["direction"]
            if x * side < 0.45:
                continue
            a, b, d = ray["origin"]
            cam = ray["camera"]
            obs = ray["observationId"]
            sample = tracks.get(cam, {}).get(i)
            if (
                sample
                and sample["observationId"] == obs
                and sample["readyAt"] <= i / FPS + RANGE_DELAY + 1e-8
            ):
                depths.append(sample["depth"])
            rays.append((y / abs(x), z / abs(x), a * side, b, d, obs, cam))
        if rays:
            sides[side][i] = (median(depths) if depths else None, rays)
    return sides, blocked


def _candidates(sides, blocked, deadline):
    for side, data in sides.items():
        frames = {
            j
            for i, (d, _) in data.items()
            if d and d > 7
            for j in range(i - 12, i + 13)
        }
        for i in sorted(frames):
            if i < 0 or (i + WINDOW) / FPS + RANGE_DELAY > deadline + 1e-8:
                continue
            points = [
                (j, data[j]) for j in range(i - WINDOW, i + WINDOW + 1) if j in data
            ]
            if len(points) < 6 or min(abs(j - i) for j, _ in points) > 6:
                continue
            if any(k in sides[-side] or k in blocked for k in range(i - 10, i + 11)):
                continue
            options = []
            for size in (10, 14, 16, WINDOW):
                chunk = [(j, a) for j, a in points if abs(j - i) <= size]
                fit = _fit(chunk, i)
                if fit:
                    options.append((fit, chunk))
            if options:
                yield i, side, min(options, key=lambda q: q[0][0])


def recover(tracks, deadline, rows):
    """Use filtered optical packets at 30 Hz, without the journal header.

    Release the local optimum only when every possible competing window has
    also matured. The scoring path must not use the backdated apex time.
    """
    sides, blocked = _points(tracks, rows)
    fits = {(i, side): opt for i, side, opt in _candidates(sides, blocked, deadline)}
    for (i, side), (fit, points) in sorted(fits.items()):
        at = (i + WINDOW + LOOKAHEAD) / FPS + RANGE_DELAY
        if at > deadline + 1e-8:
            continue
        if any(
            (fits[j, side][0][0], j) < (fit[0], i)
            for j in range(i - LOOKAHEAD, i + LOOKAHEAD + 1)
            if (j, side) in fits
        ):
            continue
        _, y, z, v, vy, w, vz = fit
        rays = [r for _, (_, group) in points for r in group]
        cameras = Counter(r[-1] for r in rays)
        yield {
            "t": i / FPS,
            "availableAt": at,
            "surface": "rear_glass",
            "side": side,
            "method": "rear_tangent",
            "position": (side * PLANE, y, z),
            "before": (side * v, vy, vz),
            "after": (-side * w, vy, vz),
            "camera": cameras.most_common(1)[0][0],
            "supportIds": [r[-2] for r in rays],
            "observed": False,
            "scoreEligible": False,
        }


def merge(events, tracks, deadline, rows):
    """Resolve overlapping rear contacts before publishing the earlier estimator.

    Wait for every tangent fit whose apex is within 300 ms of the local turn.
    The pending turn can only be replaced before its release. Other surfaces
    keep their original clocks. The caller still sorts on availableAt.
    """
    radius = 0.3
    delay = (WINDOW + LOOKAHEAD) / FPS + RANGE_DELAY
    strong = list(recover(tracks, deadline, rows))
    yield from strong
    for event in events:
        if event["surface"] != "rear_glass":
            yield event
            continue
        ready = max(event["availableAt"], event["t"] + radius + delay)
        if ready > deadline + 1e-8:
            continue
        if any(
            q["side"] == event["side"] and abs(q["t"] - event["t"]) <= radius
            for q in strong
        ):
            continue
        yield {**event, "availableAt": ready}
