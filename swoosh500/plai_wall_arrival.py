"""Provisional wall-first review when a lob hides the opposing stroke.

A rising departure and a later steep arrival on the same half can straddle
a blind interval. Never fit across that gap. Estimate the collision from the
incoming arc alone, before the low rebound that prompted the original call.
"""

import json
import math
from bisect import bisect_right
from itertools import pairwise
from statistics import median

from .plai_rig_contact import DRAG, _first_wall, _fit
from .plai_rig_exchange import winner
from .plai_wall_review import WEAK_ENDINGS


def _arrival(tape, event):
    if (
        event["evidence"] not in WEAK_ENDINGS | {"angular_double_bounce"}
        or "start" not in event
        or any(
            event.get(k) for k in ("confirmed", "scoreEligible", "serve", "weakServe")
        )
    ):
        return
    t = event["t"]
    n = bisect_right(tape.ready, event["availableAt"])
    if not n or tape.times[n - 1] < t + 1.5:
        return
    rows = tape.through(max(t - 5, event["start"]), t)
    if not rows or t - rows[-1].t > 0.1 or event["side"] != winner(rows[-1].side):
        return
    side = rows[-1].side
    # Require a prior exchange. A few isolated opposite-lens flashes after
    # the stop cannot establish a reply, but a stereo or sustained one can.
    if sum(q.side != side for q in rows) < 3:
        return
    other = [q for q in tape.through(t + 1e-6, tape.times[n - 1]) if q.side != side]
    if len(other) >= 4 or any(math.isfinite(q.depth) for q in other):
        return
    i = len(rows) - 1
    while i and rows[i].t - rows[i - 1].t < 0.5:
        i -= 1
    if i < 3 or any(q.side != side for q in rows[i - 3 :]):
        return
    before, first = rows[i - 3 : i], rows[i]
    if (
        first.t - before[-1].t > 1.8
        or before[-1].pitch < 15
        or before[-1].pitch - before[0].pitch < 2
        or before[-1].t - before[0].t > 0.15
        or first.pitch < 18
        or abs(first.az) < 15
    ):
        return
    j = i + 1
    while j < len(rows) and rows[j].t - rows[j - 1].t <= 0.08:
        j += 1
    arc, tail = rows[i:j], rows[j:]
    if (
        len(arc) < 7
        or len(tail) < 4
        or not 0.18 <= arc[-1].t - first.t <= 0.6
        or not 0.15 <= tail[0].t - arc[-1].t <= 0.5
        or sum(math.isfinite(q.depth) for q in arc) < 2
        or arc[-1].pitch < 2
        or first.pitch - arc[-1].pitch < 10
        or any(a.pitch <= b.pitch for a, b in pairwise(arc))
        or any(q.az * first.az <= 0 for q in arc + tail)
    ):
        return
    return arc, tail


def _review(event, arc, tail, rays):
    first = arc[0]
    fits = []
    for rows in (arc[:-1], arc):
        for drag in DRAG:
            state = _fit(rows, rays, first.side, first.t, drag)
            hit = _first_wall(state, drag)
            if not hit or state[3] * first.az <= 0:
                return event
            kind, dt, height = hit
            at = first.t + dt
            if (
                height < 0.45
                or not arc[-1].t < at <= tail[0].t + 0.06
                or tail[0].t - at > 0.25
                or not 0.15 <= event["t"] - at <= 1.5
            ):
                return event
            fits.append((kind, at, height))
    kinds, stamps, heights = zip(*fits, strict=True)
    spread = max(stamps) - min(stamps)
    if spread > 0.08 or len(set(kinds)) != 1:
        return event
    # The next bearings must agree with an inward side rebound or a
    # low return from the back wall. A disappearance alone does not count.
    if kinds[0] == "side_before_floor":
        if max(abs(q.az) for q in tail[:4]) > abs(arc[-1].az) - 6:
            return event
    elif max(q.pitch for q in tail[:4]) > 5 or abs(tail[0].az - arc[-1].az) > 6:
        return event
    return {
        **event,
        "side": winner(-first.side),
        "priorEvidence": event["evidence"],
        "evidence": "projected_" + kinds[0],
        "wallAt": median(stamps),
        "wallHeightM": median(heights),
        "wallSpreadS": spread,
        "wallFitCount": len(fits),
        "wallMethod": "receiver-arrival",
        "confirmed": False,
        "confidence": "review",
        "scoreEligible": False,
    }


def recheck(optical, tape, calls):
    """Reconsider only weak calls, using raw camera rays already released."""
    candidates = {i: a for i, e in enumerate(calls) if (a := _arrival(tape, e))}
    if not candidates:
        return calls
    needed = {q.t for arc, _ in candidates.values() for q in arc}
    with optical.open() as stream:
        next(stream)
        rays = {
            r["t"]: r["candidates"]
            for r in map(json.loads, stream)
            if r["t"] in needed and r["candidates"]
        }
    result = list(calls)
    for i, (arc, tail) in candidates.items():
        if all(q.t in rays for q in arc):
            result[i] = _review(calls[i], arc, tail, rays)
    return result
