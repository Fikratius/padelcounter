"""Review a wide, interrupted crossing without using a low tail as a bounce.

A camera near the net often loses stereo near a post. A straight horizontal
path still constrains azimuth on the other half, even without an absolute
range. A large, growing inward deviation before a floor dip is consistent
with a side enclosure fault or an unrelated ball. This is a provisional
side decision, never a measured contact, a new point or a change of clock.
"""

import math
from bisect import bisect_right
from itertools import pairwise
from statistics import median

import numpy as np

from .plai_phases import bursts
from .plai_rig_contact import DRAG
from .plai_rig_exchange import winner
from .plai_wall_review import WEAK_ENDINGS


def _deviation(launch, crossing, tail, drag):
    """Fit signed longitudinal distance d and outward speeds in arbitrary units."""
    origin = launch[-1].t

    def offset(p):
        return -math.expm1(-drag * (p.t - origin)) / drag

    arc = [*launch, crossing]
    # Lateral position at the last outgoing bearing sets our unit of length.
    # tan(az) = (1 + w*offset) / (d + v*offset). Reflect the pre-net rays
    # into the receiver's coordinate frame. Avoid division near the post.
    angles = np.radians([180 - abs(p.az) for p in launch] + [abs(crossing.az)])
    dt = np.array([offset(p) for p in arc])
    s, c = np.sin(angles), np.cos(angles)
    matrix = np.column_stack((s, s * dt, -c * dt))
    (d, v, w), _, rank, _ = np.linalg.lstsq(matrix, c, rcond=None)
    if rank < 3 or not (d < 0 < d + v * dt[-1] and w > 0 and min(1 + w * dt) > 0):
        return
    residual = np.arctan2(1 + w * dt, d + v * dt) - angles
    if np.max(np.abs(np.degrees(residual))) > 3:
        return

    def inward(p):
        u = offset(p)
        return math.degrees(math.atan2(1 + w * u, d + v * u)) - abs(p.az)

    return inward(tail[0]), inward(tail[-1])


def reconsider(tape, event):
    """Use a recorded quiet interval and only bearings available at the decision."""
    if (
        event["evidence"] not in WEAK_ENDINGS
        or "start" not in event
        or event.get("confirmed")
        or event.get("scoreEligible")
        or event.get("serve")
        or event.get("weakServe")
    ):
        return event
    t = event["t"]
    n = bisect_right(tape.ready, event["availableAt"])
    if not n or tape.times[n - 1] < t + 1.5:
        return event
    groups = list(bursts(tape.through(max(t - 3, event["start"]), tape.times[n - 1])))
    if len(groups) < 3:
        return event
    launch, high, tail = groups[-3:]
    p, q = launch[-1], high[0]
    if (
        tail[-1].t != t
        or q.side == p.side
        or tail[0].side != q.side
        or event["side"] != winner(q.side)
        or min(abs(p.az), abs(q.az)) < 60
        or p.pitch < 8
        or q.t - p.t > 0.5
        or tail[0].t - high[-1].t > 0.85
        or t - q.t > 1.5
        or min(a.pitch for a in high) < 1
        or len(tail) < 4
        or not 0.12 <= t - tail[0].t <= 0.5
        # A low reappearance already on its way up can be the rebound
        # of a floor-first drive. Require an elevated, descending return.
        or tail[0].pitch < 2
        or tail[0].pitch - min(a.pitch for a in tail) < 1
        or min(a.pitch for a in tail) < -2
        or max(a.pitch for a in tail) > 10
        or any(a.az * p.az <= 0 for a in (*high, *tail))
        or any(b.t - a.t > 0.12 for a, b in pairwise(tail))
    ):
        return event
    # Require consistent fits under different drag and launch windows.
    # Each one must predict the ball farther outside, with a widening gap.
    deviations = []
    for span in (0.20, 0.30):
        arc = [a for a in launch if p.t - a.t <= span + 1e-6]
        if (
            len(arc) < 5
            or abs(p.az) - abs(arc[0].az) < 20
            or any(a.az * p.az <= 0 for a in arc)
            or any(b.t - a.t > 0.10 + 1e-6 for a, b in pairwise(arc))
        ):
            return event
        for drag in DRAG:
            error = _deviation(arc, q, tail, drag)
            if error is None:
                return event
            first, last = error
            if first < 0 or last < 8 or last - first < 4:
                return event
            deviations.append(last)
    return {
        **event,
        "side": winner(-q.side),
        "priorEvidence": event["evidence"],
        "evidence": "interrupted_wide_cross",
        "inwardDeviationDeg": median(deviations),
        "confirmed": False,
        "scoreEligible": False,
        "confidence": "review",
    }
