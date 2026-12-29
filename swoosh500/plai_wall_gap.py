"""Review a wide drive whose wall impact is hidden between the two lens pairs.

Require consistent stereo-supported incoming fits, a receiver observation
near the projected wall and an inward rebound on the same half. The timing
and side are hypotheses only. Never treat a disappearance alone as contact.
"""

import itertools
import json
import math
from bisect import bisect_right
from statistics import median

from .plai_phases import bursts
from .plai_rig_contact import DRAG, R, _first_wall, _fit
from .plai_rig_exchange import winner


def approaching_post(tape, event):
    """A late fast sweep toward a post contradicts quiet before publication."""
    if (
        event["evidence"] != "quiet_after_exchange"
        or event.get("confirmed")
        or event.get("scoreEligible")
    ):
        return False
    n = bisect_right(tape.ready, event["availableAt"])
    if n == 0:
        return False
    last = tape.times[n - 1]
    for g in bursts(tape.through(max(event["t"] + 0.25, last - 0.6), last)):
        if len(g) < 4 or last - g[-1].t > 0.35:
            continue
        a, b = g[0], g[-1]
        if (
            winner(b.side) != event["side"]
            and 0.07 <= b.t - a.t <= 0.35
            and abs(b.az) >= 65
            and abs(b.az) - abs(a.az) > 12
            and min(q.pitch for q in g) > 2
            and all(q.az * b.az > 0 for q in g)
            and all(
                y.t - x.t <= 0.1 and abs(y.az) >= abs(x.az) - 1
                for x, y in itertools.pairwise(g)
            )
        ):
            return True
    return False


def _impact(incoming, first, rays):
    p = incoming[-1]
    if not (
        0.2 <= first.t - p.t <= 0.75
        and p.pitch > 10
        and abs(p.az) > 45
        and first.pitch > 0
        and first.az * p.az > 0
        and first.side == -p.side
    ):
        return
    # Fit time origin 100 ms beyond the last pre-net observation. Reject
    # any fit that has not crossed the net by then, or already hit a wall.
    origin = p.t + 0.10
    times = []
    for span in (0.30, 0.40):
        arc = [q for q in incoming if p.t - q.t <= span + 1e-6]
        if (
            len(arc) < 9
            or p.t - arc[0].t < span - 0.05
            or min(q.pitch for q in arc) < 1
            or any(b.t - a.t > 0.08 for a, b in itertools.pairwise(arc))
        ):
            return
        stereo = [q for q in arc if math.isfinite(q.depth)]
        if len(stereo) < 5 or stereo[0].depth - stereo[-1].depth < 1.2:
            return
        for drag in DRAG:
            state = _fit(arc, rays, first.side, origin, drag)
            hit = _first_wall(state, drag)
            if not hit or hit[0] != "side_before_floor" or hit[2] < 0.45:
                return
            _, dt, h = hit
            _x, y, _z, vx, vy, _vz = state
            if vx * first.az <= 0 or not -0.05 <= first.t - origin - dt <= 0.23:
                return
            depth = y - vy * math.expm1(-drag * dt) / drag
            angle = math.degrees(math.atan2(5 - R, depth))
            pitch = math.degrees(math.atan2(h - 0.76, math.hypot(5 - R, depth)))
            if abs(abs(first.az) - angle) > 12 or abs(first.pitch - pitch) > 10:
                return
            times.append(origin + dt)
    if max(times) - min(times) <= 0.1:
        return median(times)


def recover(tape, event, rays):
    if (
        event.get("reason") != "airborne_uncertain"
        or event["evidence"] != "lost_flight"
        or event.get("confirmed")
        or event.get("scoreEligible")
        or event.get("serve")
        or event.get("weakServe")
        or "start" not in event
    ):
        return
    t = event["t"]
    n = bisect_right(tape.ready, event["availableAt"])
    if not n or tape.times[n - 1] < t + 1.5:
        return
    rows = tape.through(max(event["start"], t - 5), t)
    late = tape.through(t + 1e-6, tape.times[n - 1])
    # Ignore isolated monocular flashes and low handling well after the
    # stop, but veto a stereo return or a coherent new flight.
    live = [q for q in late if q.t < t + 1.5 or q.pitch >= 0]
    if len(late) > 5 or len(live) > 1 or any(math.isfinite(q.depth) for q in live):
        return
    if not rows or rows[-1].t != t:
        return
    groups = list(bursts(rows))
    if len(groups) < 4:
        return
    # Only the final transfer can explain an apparent airborne loss.
    side = groups[-1][0].side
    i = len(groups) - 1
    while i > 0 and groups[i - 1][0].side == side:
        i -= 1
    if (
        i < 3
        or any(len(g) < 5 for g in groups[i - 3 : i])
        or not (groups[i - 3][0].side == groups[i - 1][0].side != groups[i - 2][0].side)
    ):
        return
    post = [q for g in groups[i:] for q in g]
    first = post[0]
    if (
        len(post) < 6
        or not 0.25 <= t - first.t <= 1.65
        or not any(
            0 < q.t - first.t <= 0.6 and abs(first.az) - abs(q.az) > 12 for q in post
        )
    ):
        return
    when = _impact(groups[i - 1], first, rays)
    if when is not None and when <= t:
        return {
            "t": when,
            "start": event["start"],
            "side": winner(-side),
            "availableAt": event["availableAt"],
            "evidence": "projected_side_rebound",
            "priorEvidence": event["evidence"],
            "confirmed": False,
            "scoreEligible": False,
            "confidence": "review",
        }


def review(optical, tape, removed):
    """Only release a replacement at the original rejected call's deadline."""
    candidates = [q for q in removed if q["reason"] == "airborne_uncertain"]
    if not candidates:
        return []
    with optical.open() as stream:
        next(stream)
        rays = {
            row["t"]: row["candidates"]
            for row in map(json.loads, stream)
            if row["candidates"]
        }
    return [p for q in candidates if (p := recover(tape, q, rays))]
