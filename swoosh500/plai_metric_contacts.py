"""Provisional contacts from the delayed, per-lens photometric range stream.

Position clipping at a court boundary cannot establish contact. Require
a turn in that surface's normal velocity, with compatible tangential
motion. A possible stroke or ambiguous gap separates two bounce counts.
"""

import itertools
import json
import math
from collections import Counter, defaultdict
from statistics import median

from .plai_net_return import approach, low_return
from .plai_rig_judge import write

FPS = 30
R = 0.0325


def xyz(row):
    return (row["side"] * row["depth"], row["lateral"], row["height"])


def speed(track, i, around):
    p = xyz(track[i])
    return tuple(
        median((xyz(track[j])[k] - p[k]) * FPS / (j - i) for j in around)
        for k in range(3)
    )


def classify(p, v, w):
    """Test court normals. Ambiguous floor/wall corners stay unresolved."""
    x, y, z = p
    if max(math.hypot(*v), math.hypot(*w)) > 42:
        return
    options = []
    # distance, axis, normal pointing back into the court
    for surface, distance, axis, sign, limit in (
        ("floor", z - R, 2, 1, 0.17),
        ("rear_glass", 10 - abs(x) - R, 0, -math.copysign(1, x), 0.28),
        ("side_wall", 5 - abs(y) - R, 1, -math.copysign(1, y), 0.25),
        ("net", abs(x) - R, 0, math.copysign(1, x), 0.27),
    ):
        if distance > limit or distance < -0.05:
            continue
        incoming, outgoing = -sign * v[axis], sign * w[axis]
        if incoming < 1.05 or outgoing < (0.38 if surface == "net" else 0.9):
            continue
        if outgoing > incoming * 1.3 + 1.2:
            continue
        if surface == "net" and (
            z > 0.93 or outgoing > 0.65 * incoming or incoming < 2.2
        ):
            continue
        if surface == "rear_glass" and z > 3:
            continue
        # Side panels can be glass or mesh. Only name a glass wall at the rear.
        lateral = math.hypot(*(w[j] - v[j] for j in range(3) if j != axis))
        if lateral > max(3.8, 0.65 * (incoming + outgoing)):
            continue
        options.append(surface)
    if len(options) == 1:
        return options[0]
    if len(options) > 1:
        return "corner"
    impulse = math.dist(v, w)
    if (
        z > 0.25
        and abs(x) > 0.6
        and abs(x) < 9.5
        and abs(y) < 4.55
        and impulse > 7
        and sum(a * b for a, b in zip(v, w)) < 0.5 * math.hypot(*v) * math.hypot(*w)
    ):
        return "possible_stroke"


def turns(track):
    # For a given target the deadline is fixed, regardless of later visibility.
    for i, r in track.items():
        prev = [j for j in range(i - 4, i) if j in track]
        post = [j for j in range(i + 1, i + 5) if j in track]
        if len(prev) < 3 or len(post) < 3:
            continue
        ticks = prev + [i] + post
        if any(
            math.dist(xyz(track[a]), xyz(track[b])) > 1.35 * (b - a) + 0.18
            for a, b in itertools.pairwise(ticks)
        ):
            continue
        v = speed(track, i, prev)
        w = speed(track, i, post)
        p = xyz(r)
        kind = classify(p, v, w)
        if not kind:
            continue
        axis = 2 if kind == "floor" else 1 if kind == "side_wall" else 0
        if kind == "floor" and any(track[j]["height"] < p[2] - 0.05 for j in ticks):
            continue
        if kind in ("rear_glass", "side_wall") and any(
            abs(xyz(track[j])[axis]) > abs(p[axis]) + 0.08 for j in ticks
        ):
            continue
        yield {
            "t": r["t"],
            "availableAt": (i + 4) / FPS + 0.3,
            "surface": kind,
            "side": r["side"],
            "position": p,
            "before": v,
            "after": w,
            "camera": r["camera"],
            "supportIds": [track[j]["observationId"] for j in ticks],
            "observed": False,
            "scoreEligible": False,
        }


def extract(area, optical):
    """Bind all estimates to surviving rays, including the support window."""
    with optical.open() as f:
        h = json.loads(next(f))
        if (h["fps"], h["clockId"], h["start"]) != (FPS, "twin-pixels", 0):
            raise ValueError("Metric contacts require a 30 Hz virtual replay")
        allowed = {}
        deadline = 0
        for row in map(json.loads, f):
            deadline = row["readyAt"]
            for ray in row["candidates"]:
                allowed[ray["observationId"]] = (ray["camera"], row["t"])
    tracks = defaultdict(dict)
    with area.open() as f:
        for q in map(json.loads, f):
            i = round(q["t"] * FPS)
            if (
                q["method"] != "apparent_area"
                or q["observed"]
                or q["scoreEligible"]
                or not abs(i / FPS - q["t"]) < 1.0e-6
                or not abs(q["readyAt"] - q["t"] - 0.30) < 1.0e-6
                or not all(map(math.isfinite, xyz(q)))
                or q["side"] not in (-1, 1)
            ):
                raise ValueError("Unexpected range source or release clock")
            cam = q["camera"]
            obs = q["observationId"]
            if (
                cam not in (f"{q['side']}:0", f"{q['side']}:1")
                or not 0 < q["depth"] <= 10.001
            ):
                raise ValueError("Range does not match its lens")
            if allowed.get(obs) != (cam, q["t"]):
                continue
            support = set(q["supportIds"])
            if (
                len(support) < 2
                or obs in support
                or any(
                    k not in allowed
                    or allowed[k][0] != cam
                    or abs(allowed[k][1] - q["t"]) > 0.100001
                    for k in support
                )
            ):
                continue
            if i in tracks[cam]:
                raise ValueError("Duplicate measurement")
            tracks[cam][i] = q
    return tracks, deadline


def contacts(tracks, deadline, rows=None):
    last = {}
    events = list(low_return(tracks, deadline))
    for tr in tracks.values():
        events.extend(turns(tr))
        events.extend(occluded(tr))
        events.extend(approaches(tr))
    if rows is not None:
        from .plai_rear_glass import merge

        events = merge(events, tracks, deadline, rows)
    for row in sorted(events, key=lambda q: q["availableAt"]):
        key = row["side"], row["surface"]
        if (
            row["availableAt"] > deadline + 1.0e-8
            or row["t"] - last.get(key, -1) < 0.18
        ):
            continue
        last[key] = row["t"]
        yield row


def journal(area, optical, out, *, rows=None):
    tracks, end = extract(area, optical)
    items = list(contacts(tracks, end))
    review = {}
    if rows is not None:
        # Sparse turns often span a complete loss of the ball. Do not let
        # an extrapolated contact replace evidence used to award points.
        proposed = [
            q for q in contacts(tracks, end, rows) if q["surface"] == "rear_glass"
        ]
        review = {
            "rearCandidates": len(proposed),
            "rearTangent": sum(q.get("method") == "rear_tangent" for q in proposed),
            "rearSha256": write(out.with_name("rear-candidates.jsonl"), proposed),
        }
    digest = write(out, items)
    return (
        tracks,
        items,
        {
            "schema": "metric-contacts-v1",
            **review,
            "sha256": digest,
            "counts": Counter(x["surface"] for x in items),
            "scoreEligible": False,
        },
    )


def approaches(track):
    """A projection into the blind strip is never evidence of a stop."""
    for t, side, z, y, speed, _, _, samples in approach(track):
        r = samples[-1]
        yield {
            "t": r["t"],
            "availableAt": r["readyAt"],
            "surface": "net_approach",
            "side": side,
            "position": xyz(r),
            "planeHeight": z,
            "secondsToPlane": t - r["t"],
            "normalSpeed": speed,
            "camera": r["camera"],
            "supportIds": [q["observationId"] for q in samples],
            "observed": False,
            "scoreEligible": False,
        }


def occluded(track):
    """Find an impulse inside a short gap by meeting two independent flights.

    Fit on either side of the blind interval, with gravity. No interpolated
    samples enter the next fit. The intersection is never a measured center.
    """
    ticks = sorted(track)
    for i, j in itertools.pairwise(ticks):
        if not 2 <= j - i <= 11:
            continue
        a, b = track[i], track[j]
        if a["side"] != b["side"]:
            continue
        left = [k for k in range(i - 4, i) if k in track]
        right = [k for k in range(j + 1, j + 5) if k in track]
        if min(len(left), len(right)) < 3:
            continue

        def fit(k, other):
            p = xyz(track[k])
            values = []
            for h in other:
                dt = (h - k) / FPS
                values.append(
                    [
                        (x - y) / dt + (4.905 * dt if n == 2 else 0)
                        for n, (x, y) in enumerate(zip(xyz(track[h]), p))
                    ]
                )
            vel = tuple(map(median, zip(*values)))

            def forecast(t):
                return (
                    p[0] + vel[0] * t,
                    p[1] + vel[1] * t,
                    p[2] + vel[2] * t - 4.905 * t * t,
                )

            error = max(
                math.dist(forecast((h - k) / FPS), xyz(track[h])) for h in other
            )
            return vel, forecast, error

        v, front, err1 = fit(i, left)
        w, back, err2 = fit(j, right)
        dt = (j - i) / FPS
        direct = meet(front, back, v, w, dt, a["side"], max(err1, err2))
        if direct is None:
            continue
        tau, p, vin, vout, kind = direct
        yield {
            "t": a["t"] + tau,
            "availableAt": (j + 4) / FPS + 0.3,
            "surface": kind,
            "side": a["side"],
            "position": p,
            "before": vin,
            "after": vout,
            "camera": a["camera"],
            "gapFrames": j - i - 1,
            "supportIds": [track[k]["observationId"] for k in [*left, i, j, *right]],
            "observed": False,
            "scoreEligible": False,
        }


def meet(front, back, v, w, dt, side, error):
    """Solve for the impulse between flight segments, including gravity."""
    if error > 0.29:
        return
    diff = [x - y for x, y in zip(back(-dt), front(0))]
    delta = [x - y for x, y in zip(v, (*w[:2], w[2] + 9.81 * dt))]
    norm = sum(x * x for x in delta)
    if norm < 9:
        return
    tau = sum(x * y for x, y in zip(diff, delta)) / norm
    if not 0 < tau < dt:
        return
    spread = math.dist(front(tau), back(tau - dt))
    p = tuple((x + y) * 0.5 for x, y in zip(front(tau), back(tau - dt)))
    vin = (*v[:2], v[2] - 9.81 * tau)
    vout = (*w[:2], w[2] - 9.81 * (tau - dt))
    if not (0 <= p[2] <= 5 and p[0] * side > 0):
        return
    kind = None
    if (
        spread <= 0.23
        and error <= 0.25
        and dt <= 5 / FPS
        and abs(p[0]) <= 10
        and abs(p[1]) <= 5
    ):
        kind = classify(p, vin, vout)
        if kind and kind != "possible_stroke":
            return tau, p, vin, vout, kind
    # A deeper blind interval is admissible only at the rear glass.
    # Independently project both limbs to the physical boundary and check
    # that they arrive together with consistent tangential velocities.
    if (
        max(math.hypot(*vin), math.hypot(*vout)) <= 42
        and v[0] * side > 4
        and 0.23 < -w[0] / v[0] < 1.04
        and spread < 0.40
        and abs(p[0] * side - (10 - R)) < 0.45
        and 0.18 < p[2] < 2.95
        and abs(p[1]) < 4.75
        and math.dist(vin[1:], vout[1:]) < 3
    ):
        first = (side * (10 - R) - front(0)[0]) / v[0]
        second = dt + (side * (10 - R) - back(0)[0]) / w[0]
        if abs(first - second) < 0.08 and 0 < first < 0.21 and 0 < dt - second < 0.21:
            return tau, p, vin, vout, "rear_glass"
    if kind == "possible_stroke":
        return tau, p, vin, vout, kind
