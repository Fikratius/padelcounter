"""Look for a wide, unanswered drive that bends inward beyond the post.

The two halves traverse disjoint fields of view. A single supported arc
across the net can still constrain which boundary is reached first. Require
a subsequent track that diverges inwards from free flight, then low motion.
These are proposals for virtual cameras, never certified contacts.
"""

import json
import math
from itertools import pairwise
from statistics import median

from .plai_rig_contact import DRAG, _first_wall, _fit
from .plai_rig_exchange import winner


def _crossings(tape):
    for i, (p, q) in enumerate(pairwise(tape.rows), start=1):
        if (
            i < 6
            or p.side == q.side
            or p.az * q.az <= 0
            or min(abs(p.az), abs(q.az)) < 60
            or max(abs(p.az), abs(q.az)) >= 90
            or not 0.06 <= q.t - p.t <= 0.4
            or min(p.pitch, q.pitch) < 4
        ):
            continue
        launch = tape.rows[i - 6 : i]
        if (
            not 0.09 <= p.t - launch[0].t <= 0.25
            or abs(p.az) - abs(launch[0].az) < 10
            or any(a.side != p.side or a.az * p.az <= 0 or a.pitch <= 0 for a in launch)
            or any(
                b.t - a.t > 0.08 or abs(b.az) <= abs(a.az) for a, b in pairwise(launch)
            )
        ):
            continue
        # A previous flight on the receiving half distinguishes an exchange
        # from a possible service or an isolated pass across the net.
        prior = [r for r in tape.through(q.t - 2.5, launch[0].t) if r.side == q.side]
        if len(prior) < 6 or sum(math.isfinite(r.depth) for r in prior) < 3:
            continue
        through = q.t + 2.25
        ready = tape.release(through)
        if ready is None:
            continue
        after = tape.through(q.t, through)
        tail = [a for a in after if a.t <= q.t + 0.65]
        if (
            len(tail) < 8
            or any(r.side != q.side for r in after)
            or any(r.az * q.az <= 0 or r.pitch < -3 for r in tail)
            or any(b.t - a.t > 0.26 for a, b in pairwise(tail))
            or q.pitch - min(r.pitch for r in tail) < 5
            or abs(q.az) - abs(tail[-1].az) < 25
            or sum(r.t > q.t + 0.65 and r.pitch < 0 for r in after) < 3
            or any(r.t > q.t + 0.65 and r.pitch > 5 for r in after)
        ):
            continue
        yield prior[0].t, launch, tail, ready


def _deflection(state, drag, t, p):
    x, y, _, vx, vy, _ = state
    u = -math.expm1(-drag * (p.t - t)) / drag
    return math.degrees(math.atan2(abs(x + vx * u), y + vy * u)) - abs(p.az)


def _impact(launch, tail, rays):
    p, q = launch[-1], tail[0]
    # Place the fit origin just beyond the net, by interpolating azimuth.
    t = p.t + (q.t - p.t) * (90 - abs(p.az)) / (180 - abs(p.az) - abs(q.az)) + 0.04
    # Keep one maximal contiguous prefix consistent with free flight. Do
    # not retry shorter windows if its projected first boundary is the floor.
    end = 0
    for i, r in enumerate(tail, start=1):
        if (
            r.t - q.t > 0.35
            or _fit(launch + tail[:i], rays, q.side, t, DRAG[1]) is None
        ):
            break
        end = i
    if not end or len(tail) - end < 4:
        return
    inbound, turn = tail[:end], tail[end:]
    if turn[0].t - inbound[-1].t > 0.12 or min(r.pitch for r in inbound) < -1:
        return
    estimates = []
    for group in (launch, launch[1:]):
        for drag in DRAG:
            state = _fit(group + inbound, rays, q.side, t, drag)
            wall = _first_wall(state, drag)
            if not wall or wall[0] != "side_before_floor" or state[3] * q.az <= 0:
                return
            at = t + wall[1]
            if (
                wall[2] < 0.2
                or at <= inbound[-1].t
                or abs(at - turn[0].t) > 0.12
                or state[2] < 1
            ):
                return
            # At least three successive bearings must be well inside
            # the extrapolated path. An isolated glint cannot confirm it.
            inward = [_deflection(state, drag, t, r) for r in turn]
            if (
                min(inward) < 1
                or min(inward[-3:]) < 8
                or median(inward[-3:]) - inward[0] < 4
            ):
                return
            estimates.append((at, wall[2]))
    times, heights = zip(*estimates, strict=True)
    spread = max(times) - min(times)
    if spread < 0.1:
        return median(times), median(heights), spread, len(estimates)


def recover(optical, tape):
    """Offer provisional side-wall faults only after a complete reply window."""
    candidates = list(_crossings(tape))
    if not candidates:
        return []
    needed = {r.t for _, launch, tail, _ in candidates for r in launch + tail}
    with optical.open() as stream:
        next(stream)
        rays = {
            r["t"]: r["candidates"]
            for r in map(json.loads, stream)
            if r["t"] in needed and r["candidates"]
        }
    events = []
    for start, launch, tail, ready in candidates:
        if not all(r.t in rays for r in launch + tail):
            continue
        hit = _impact(launch, tail, rays)
        if hit:
            t, height, spread, count = hit
            events.append(
                {
                    "t": t,
                    "start": start,
                    "side": winner(-tail[0].side),
                    "availableAt": ready,
                    "evidence": "projected_side_rebound",
                    "wallMethod": "crossing-deflection",
                    "wallAt": t,
                    "wallHeightM": height,
                    "wallSpreadS": spread,
                    "wallFitCount": count,
                    "confirmed": False,
                    "scoreEligible": False,
                    "confidence": "review",
                }
            )
    return events
