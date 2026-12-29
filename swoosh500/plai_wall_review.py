"""Check the order of wall and floor before crediting a weak low finish.

The visible drop can be a rebound from a direct wall fault. Fit prefixes
of the approaching trajectory to avoid fitting the rebound as part of the
incoming shot. Never move the publication time or add a point at EOF.
"""

import json
from itertools import pairwise
from statistics import median

from .plai_rig_contact import DRAG, _first_wall, _fit
from .plai_rig_exchange import winner

WEAK_ENDINGS = frozenset(("low_after_return", "angular_floor_tail", "lost_flight"))


def _hypotheses(rows, rays, *, bridge=False):
    """Vary the incoming and receiving support independently.

    A near-net blind spot can leave just a few receiver samples before
    the rebound. A short prefix alone is inconclusive. The bridge needs
    long support on the striking side and multiple cuts on both sides.
    """
    side = rows[-1].side
    j = len(rows) - 1
    while j > 0 and rows[j - 1].side == side and rows[-1].t - rows[j - 1].t < 1.55:
        j -= 1
    head = rows[j:]
    first = head[0].t
    if len(head) < 4 or max(r.pitch for r in head) < 8:
        return
    before = []
    for q in reversed(rows[:j]):
        if q.side == side or first - q.t > 0.77 or q.pitch < 3:
            break
        before.insert(0, q)
    if len(before) < 2:
        return
    if bridge:
        if (
            len(before) < 5
            or max(r.pitch for r in head) < 10
            or first - before[-1].t > 0.5
        ):
            return
        sizes = {4, 7, 10, len(before)}
    else:
        sizes = {2, min(len(before), 5), len(before)}
    for n in range(2 if bridge else 4, len(head) + 1):
        span = head[n - 1].t - first
        if bridge:
            if span > 0.70 or head[n - 1].pitch < 0:
                break
        else:
            if (
                span > 0.70
                or head[n - 1].pitch < -4
                or any(b.t - a.t > 0.20 for a, b in pairwise(head[:n]))
            ):
                break
            if span < 0.12:
                continue
        for size in sorted(sizes):
            if size > len(before) or size + n < 8:
                continue
            arc = before[-size:] + head[:n]
            if bridge and (
                any(b.t - a.t > 0.50 for a, b in pairwise(arc))
                or any(not rays.get(q.t) for q in arc)
            ):
                continue
            # Each ballistic fit must clear the ground at the same wall
            # under all three aerodynamic assumptions.
            fits = []
            for drag in DRAG:
                hit = _first_wall(_fit(arc, rays, side, first, drag), drag)
                if not hit:
                    break
                kind, dt, h = hit
                at = first + dt
                if (
                    not -0.03 <= at - arc[-1].t <= (0.60 if bridge else 0.42)
                    or not -0.15 <= rows[-1].t - at <= (0.85 if bridge else 0.71)
                    or any(q.pitch < -3.7 and q.t < at - 0.07 for q in head)
                ):
                    break
                fits.append((kind, at, h))
            if len(fits) == len(DRAG):
                yield n, size, fits


def review(rows, rays, event):
    if (
        not rows
        or event.get("confirmed")
        or event.get("scoreEligible")
        or event["evidence"] not in WEAK_ENDINGS
        or event["side"] != winner(rows[-1].side)
        or event["t"] - rows[-1].t > 0.15
    ):
        return event
    for bridge in (False, True):
        fits = list(_hypotheses(rows, rays, bridge=bridge))
        decision = _consensus(fits, rows[-1].side, event, bridge)
        if decision is not event:
            return decision
    return event


def _consensus(hypotheses, side, event, bridge):
    if (
        len(hypotheses) < (6 if bridge else 3)
        or len({n for n, _, _ in hypotheses}) < 2
        or (bridge and len({m for _, m, _ in hypotheses}) < 2)
    ):
        return event
    fits = [hit for _, _, group in hypotheses for hit in group]
    kinds, stamps, heights = zip(*fits, strict=True)
    contact = median(stamps)
    # Overlapping cuts are a stability test, not independent votes.
    # Early, short prefixes have the largest extrapolation error.
    # Require agreement on the wall even for those, and bound both the
    # central 80% and the full spread in predicted time of contact.
    ordered = sorted(stamps)
    cut = len(ordered) // 10
    if (
        len(set(kinds)) != 1
        or ordered[-1 - cut] - ordered[cut] > 0.18
        or ordered[-1] - ordered[0] > 0.30
        or median(heights) < 0.4
        or contact > event["availableAt"] - 0.5
    ):
        return event
    return {
        **event,
        "side": winner(-side),
        "evidence": "projected_" + kinds[0],
        "priorEvidence": event["evidence"],
        "wallAt": contact,
        "wallHeightM": median(heights),
        "wallFitCount": len(fits),
        **({"wallMethod": "crossing-prefixes"} if bridge else {}),
        "wallSpreadS": max(stamps) - min(stamps),
    }


def recheck(optical, tape, calls):
    if not any(q["evidence"] in WEAK_ENDINGS for q in calls):
        return calls
    # Use the unaugmented tape, whose bearing and candidate list describe
    # the same unique object. No extrapolated samples or opponent identity.
    with optical.open() as f:
        next(f)
        rays = {
            row["t"]: row["candidates"]
            for row in map(json.loads, f)
            if row["candidates"]
        }
    return [review(tape.through(e["t"] - 2.4, e["t"]), rays, e) for e in calls]
