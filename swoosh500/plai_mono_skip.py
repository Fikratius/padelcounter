"""Check a short second bounce after the ball vanishes low.

One lens supplies each ballistic fit. The first angular minimum is a
conditional floor anchor. The final ray is held out of the distance fit
and must agree with the predicted second floor contact. No impact is
certified and the output must not be recycled as observed stereo.
"""

import json
from itertools import pairwise
from math import expm1, hypot
from statistics import median

import numpy as np
from scipy.optimize import brentq

from .plai_rig_exchange import winner

RADIUS = 0.0325
WAIT = 1.0


def _slope(ray):
    x, y, z = ray["direction"]
    return y / abs(x), z / abs(x)


def _fit(arc, drag):
    if any(
        r["direction"][0] * r["side"] < 0.1 or r["angularSigma"] > 0.01 for _, r in arc
    ):
        return
    t0, ray = arc[0]
    u0, v0 = _slope(ray)
    x, y, h = ray["origin"]
    h -= RADIUS
    x *= ray["side"]
    if v0 >= -0.1:
        return
    d = -h / v0
    if not 1 < d + x < 6 or abs(y + d * u0) > 4.9:
        return

    def travel(t):
        return -expm1(-drag * t) / drag

    # Once the launch point is pinned, each observed direction imposes
    # two linear constraints on the three unknown initial velocities.
    A = []
    B = []
    for t, r in arc[1:-1]:
        dt = t - t0
        u, v = _slope(r)
        w = travel(dt)
        A.extend(((-u * w, w, 0), (-v * w, 0, w)))
        B.extend(((u - u0) * d, v * d + h + 9.81 * (dt - w) / drag))
    speed, error, rank, s = np.linalg.lstsq(A, B, rcond=None)
    dx, dy, dz = speed
    if (
        rank != 3
        or s[0] > 50 * s[-1]
        or not (1.2 < dz < 5 and 2 < dx < 25 and abs(dy) < 20)
    ):
        return
    if error[0] > 0.06**2 * len(B) or max(abs(A @ speed - B)) > 0.15:
        return

    def height(t):
        return dz * travel(t) - 9.81 * (t - travel(t)) / drag

    hit = brentq(height, 0.05, 1.3)
    reach = d + dx * travel(hit)
    lateral = y + d * u0 + dy * travel(hit)
    if not (d + 1.4 < reach and x + reach < 9.7 and abs(lateral) < 4.8):
        return
    end, last = arc[-1]
    u, v = _slope(last)
    if (
        abs(end - t0 - hit) > 0.06
        or abs(h + reach * v) > 0.10
        or abs(y + u * reach - lateral) > 0.19
    ):
        return
    return t0 + hit, float(x + reach), float(lateral)


def _windows(tape):
    for a in tape.rows:
        if a.pitch > -6:
            continue
        first = tape.through(a.t - 0.22, a.t + 0.2)
        if (
            len(first) < 6
            or min(first, key=lambda p: p.pitch) != a
            or first[0].pitch - a.pitch < 4
        ):
            continue
        prior = [
            p for p in tape.through(a.t - 1.35, a.t) if p.side != a.side and p.pitch > 8
        ]
        if len(prior) < 4 or prior[-1].t < a.t - 0.75:
            continue
        # An isolated feed or deep serve is not an exchange.
        went_out = tape.through(a.t - 3.5, prior[0].t)
        if sum(p.side == a.side and p.pitch > 8 for p in went_out) < 3:
            continue
        for b in tape.through(a.t + 0.35, a.t + 0.86):
            if b.pitch > -3.8:
                continue
            ready = tape.release(b.t + WAIT)
            if ready is None:
                continue
            tail = tape.through(b.t, b.t + WAIT)[1:]
            if (tail and tail[0].t - b.t < 0.35) or any(
                p.side != a.side or p.pitch > 20 for p in tail
            ):
                continue
            arc = tape.through(a.t, b.t)
            if len(arc) < 8 or any(p.side != a.side or p.pitch > 0 for p in arc):
                continue
            mid = max(arc, key=lambda p: p.pitch)
            if mid.pitch - b.pitch > 1.5 and min(b.t - mid.t, mid.t - a.t) > 0.12:
                yield prior[0].t, a, b, ready


def _clear(rows, b, ready, depth, lateral):
    seen = set()
    for row in rows:
        f = row.get("players")
        if not f or abs(f["t"] - b.t) > 0.22 or f["readyAt"] > ready:
            continue
        players = [
            p["xy"] for p in f["players"] if p["observed"] and p["side"] == b.side
        ]
        if any(
            hypot(x - 5 - lateral, y - 10 - b.side * depth) < 1.75 for x, y in players
        ):
            return False
        if len(players) == 2:
            seen.add(f["t"])
    return len(seen) >= 2


def _predict(rows, a, b):
    estimates = []
    for lens in (0, 1):
        arc = [
            (r["t"], c)
            for r in rows
            if a.t <= r["t"] <= b.t
            for c in r["candidates"]
            if c["camera"] == f"{a.side}:{lens}"
        ]
        if (
            len(arc) < 8
            or arc[0][0] != a.t
            or arc[-1][0] != b.t
            or any(q[0] - p[0] > 0.2 + 1e-7 for p, q in pairwise(arc))
        ):
            continue
        for drag in (0.14, 0.22, 0.30):
            contact = _fit(arc, drag)
            if not contact:
                return
            estimates.append(contact)
    if estimates:
        t, d, y = zip(*estimates, strict=True)
        if max(t) - min(t) < 0.05 and max(d) - min(d) < 0.65 and max(y) - min(y) < 0.4:
            return median(t), median(d), median(y)


def recover(tape, optical):
    windows = list(_windows(tape))
    if not windows:
        return
    with optical.open() as stream:
        next(stream)
        packets = iter(map(json.loads, stream))
        row = next(packets, None)
        buf = []
        for start, a, b, ready in windows:
            buf = [r for r in buf if r["t"] >= a.t]
            while row and row["t"] <= b.t + WAIT:
                if row["t"] >= a.t:
                    buf.append(row)
                row = next(packets, None)
            rows = [r for r in buf if r["t"] <= b.t + WAIT and r["readyAt"] <= ready]
            if any(len(r["candidates"]) > 2 for r in rows):
                continue
            hit = _predict(rows, a, b)
            if hit and _clear(rows, b, ready, *hit[1:]):
                yield {
                    "start": start,
                    "t": hit[0],
                    "availableAt": ready,
                    "side": winner(b.side),
                    "evidence": "monocular_second_drop",
                    "estimatedDepthM": hit[1],
                    "confirmed": False,
                    "scoreEligible": False,
                    "confidence": "review",
                }
