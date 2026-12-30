"""Provisional receiving-side wins after an unexplained airborne deflection.

The geometric test uses one fixed lens throughout the turn. Nearby players,
the preceding return and a subsequent low stereo sighting are independent
checks. Neither the precise surface nor a wall contact is certified.
"""

import json
from itertools import pairwise
from math import hypot, radians, tan

from .plai_rig_exchange import winner

WINDOW = 0.20
WAIT = 2.2


def _context(tape, p):
    # A prior stroke towards the net is needed to distinguish an exchange
    # from a serve, practice toss or an isolated handoff.
    prior = tape.through(p.t - 3.5, p.t - 0.6)
    for i, a in enumerate(prior):
        if a.side != p.side or not a.depth > 0:
            continue
        arc = [
            b
            for b in prior[i:]
            if b.t - a.t <= 0.5 and b.side == a.side and b.depth > 0
        ]
        if (
            len(arc) >= 4
            and a.depth - arc[-1].depth > 0.7
            and arc[-1].pitch > 8
            and (
                sum(b.side != a.side and b.pitch > 8 for b in prior[i:]) >= 3
                or any(
                    b.side == a.side
                    and b.t < a.t - 0.35
                    and b.depth > 0
                    and b.height < 0.7
                    for b in prior[:i]
                )
            )
        ):
            break
    else:
        return
    tail = tape.through(p.t + WINDOW, p.t + WAIT)
    if any(b.side != p.side or b.pitch > 8 for b in tail):
        return
    low = [
        b
        for b in tail
        if 5 < b.depth <= 10
        and b.height < 0.6
        and p.az * b.az > 0
        and abs(b.az) < abs(p.az)
    ]
    if len(low) >= 2 and low[1].t - p.t < 1.2:
        return a.t


def _turn(rows, t):
    # For a free, gravity-driven flight with linear drag, lateral and
    # longitudinal displacement share one travel parameter. In a pinhole
    # view, v = z / |x| is concave as a function of u = |y / x| on that
    # flight. A large dip below the chord cannot be a smooth descent.
    rays = []
    ray = None
    sign = 0
    for q in rows:
        if not q["candidates"]:
            continue
        if len(q["candidates"]) != 1:
            return
        r = q["candidates"][0]
        if ray and (r["camera"] != ray["camera"] or r["origin"] != ray["origin"]):
            return
        ray = r
        x, y, z = r["direction"]
        if abs(x) < 0.4 or rays and y * sign <= 0:
            return
        sign = 1 if y > 0 else -1
        rays.append((q["t"], abs(y / x), z / abs(x), r["angularSigma"]))
    a = [r for r in rays if r[0] <= t]
    b = [r for r in rays if r[0] >= t]
    if min(len(a), len(b)) < 4 or a[-1][0] != t or b[0][0] != t:
        return
    if any(q[0] - p[0] > 0.08 or q[1] >= p[1] for p, q in pairwise(rays)):
        return
    left, u0, v0, _ = a[0]
    _, u, v, _ = a[-1]
    right, u1, v1, _ = b[-1]
    if min(t - left, right - t) < 0.12 or min(u0 - u, u - u1) < 0.07:
        return
    if any(q[2] >= p[2] for p, q in pairwise(a)):
        return
    # Require a local break too. A bend further along a smooth flight
    # should not move the declared contact back by a full window.
    before = next(r for r in reversed(a) if t - r[0] >= 0.055)
    after = next(r for r in b if r[0] - t >= 0.055)
    if (before[2] - v) / (before[1] - u) - (v - after[2]) / (u - after[1]) < 0.45:
        return
    # Reject a stalled or discontinuous track, and a merely shallow dip.
    ratio = ((u - u1) / (right - t)) / ((u0 - u) / (t - left))
    if not 0.5 < ratio < 2 or (v0 - v) / (t - left) < 0.55:
        return
    chord = v1 + (v0 - v1) * (u - u1) / (u0 - u1)
    if chord - v < max(0.035, 8 * max(r[3] for r in rays)):
        return
    # Intersect the bearing with the side plane only to test the hypothesis.
    # This conditional distance is not a range measurement.
    x, y, z = ray["origin"]
    reach = (5 - 0.0325 - sign * y) / u
    depth = ray["side"] * x + reach
    if 3 < depth < 9.8 and 0.35 < z + v * reach < 3:
        return depth, sign


def _clear(rows, p, depth, sign, ready):
    seen = set()
    for row in rows:
        f = row.get("players")
        if not f or f["readyAt"] > ready or abs(f["t"] - p.t) > 0.25:
            continue
        players = [
            r["xy"] for r in f["players"] if r["observed"] and r["side"] == p.side
        ]
        if any(
            hypot(x - 5 - sign * 4.9675, y - 10 - p.side * depth) < 1.8
            for x, y in players
        ):
            return False
        if len(players) == 2:
            seen.add(f["t"])
    return len(seen) >= 2


def recover(tape, optical):
    cases = []
    for p in tape.rows:
        if p.depth > 0 or not 25 < abs(p.az) < 60 or not -1.5 < p.pitch < 14:
            continue
        # Even at maximum court range and allowing 1 degree of bearing
        # error, the turn must lie clearly above a possible floor bounce.
        if 0.76 + 11.4 * tan(radians(min(0, p.pitch - 1))) < 0.25:
            continue
        at = tape.release(p.t + WAIT)
        if at is None:
            continue
        start = _context(tape, p)
        if start is not None:
            cases.append((p, start, at))
    if not cases:
        return
    with optical.open() as stream:
        next(stream)
        frames = iter(map(json.loads, stream))
        row = next(frames, None)
        around = []
        latest = -10
        for p, start, at in cases:
            if p.t - latest < WAIT:
                continue
            around = [r for r in around if r["t"] >= p.t - 0.4]
            while row and row["t"] <= p.t + WAIT:
                if row["t"] >= p.t - 0.4:
                    around.append(row)
                row = next(frames, None)
            visible = [r for r in around if r["readyAt"] <= at]
            if any(len(r["candidates"]) > 2 for r in visible):
                continue
            rays = [r for r in visible if abs(r["t"] - p.t) <= WINDOW + 1e-7]
            point = _turn(rays, p.t)
            if point and _clear(visible, p, *point, at):
                latest = p.t
                yield {
                    "start": start,
                    "t": p.t,
                    "availableAt": at,
                    "side": winner(-p.side),
                    "evidence": "unplayed_airborne_turn",
                    "confirmed": False,
                    "scoreEligible": False,
                    "confidence": "review",
                }
