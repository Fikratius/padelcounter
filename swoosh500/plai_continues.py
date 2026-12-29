"""Veto weak endings with released evidence of a reply or a broken lob.

Use the original publication deadline. A veto never establishes a winner.
"""

from bisect import bisect_right
from itertools import pairwise
from math import hypot, isfinite


def _segments(rows):
    """Do not join two angular trends across a blind interval."""
    group = []
    for p in rows:
        if group and (p.side != group[-1].side or not 0 < p.t - group[-1].t <= 0.11):
            yield group
            group = []
        group.append(p)
    if group:
        yield group


def _stereo(g):
    return [p for p in g if 0 < p.depth <= 11 and isfinite(p.height)]


def _run(g, toward):
    """Require a short, resolved stroke above the net, not just a high ray."""
    pins = _stereo(g)
    sign = -1 if toward else 1
    for i, a in enumerate(pins):
        for j in range(i + 3, len(pins)):
            b = pins[j]
            dt = b.t - a.t
            if dt > 0.23:
                break
            if min(a.depth, b.depth) > 5 or sign * (b.depth - a.depth) < max(
                1.1, 6 * dt
            ):
                continue
            run = pins[i : j + 1]
            if min(p.height for p in run) >= 1 and all(
                0 < sign * (q.depth - p.depth)
                and hypot(q.depth - p.depth, q.lateral - p.lateral, q.height - p.height)
                <= 36 * (q.t - p.t) + 0.15
                for p, q in pairwise(run)
            ):
                return True
    return False


def _broken_lob(before):
    """A fading descent plus a detached glint is not one high arrival."""
    if len(before) < 2:
        return False
    a, b = before[-2:]
    return (
        a[-1].side == b[0].side
        and 0.15 <= b[0].t - a[-1].t <= 0.36
        and b[-1].t - b[0].t <= 0.05
        and not _stereo(b)
        and len(_stereo(a)) >= 4
        and a[0].pitch - a[-1].pitch >= 15
        and a[-1].pitch < 10
        and b[0].pitch - a[-1].pitch >= 8
        and abs(b[0].az - a[-1].az) >= 20
    )


def _reason(tape, q):
    kind = q.get("evidence")
    if kind not in {"lost_flight", "low_after_return", "interrupted_lob"}:
        return
    if any(q.get(k) for k in ("confirmed", "scoreEligible", "manual", "impact")):
        return
    t = q["t"]
    i = bisect_right(tape.ready, q["availableAt"])
    if not i or tape.times[i - 1] < t:
        return
    before = list(_segments(tape.through(t - 1.5, t)))
    if not before or t - before[-1][-1].t > 0.05:
        return
    if kind == "interrupted_lob" and _broken_lob(before):
        return "airborne_uncertain", "detached_lob_tail"
    tip = before[-1]
    limit = min(t + 7, tape.times[i - 1])
    opposite = [
        g
        for g in _segments(tape.through(t + 0.1, limit))
        if g[0].side != tip[-1].side and len(g) >= 4
    ]
    # A very short monocular dip between an approach and a deep airborne
    # return cannot establish a terminal bounce.
    if (
        tip[-1].t - tip[0].t <= 0.11
        and not _stereo(tip)
        and tip[-1].pitch < 0
        and len(before) >= 2
        and before[-2][-1].side != tip[0].side
        and tip[0].t - before[-2][-1].t < 0.5
        and _run(before[-2], True)
    ):
        for g in opposite:
            if (
                g[0].t - t <= 2.5
                and g[0].pitch >= 25
                and g[0].pitch - g[-1].pitch >= 20
                and _run(g, False)
            ):
                return "rally_continues", "deep_reply_after_dip"

    # A solitary high pass may be a spare ball. Require two separate
    # launches, including a fast, stereo-supported approach to the net.
    launches = []
    last_motion = t
    for g in opposite:
        if g[0].t - last_motion > 3.5:
            break
        if abs(g[-1].pitch - g[0].pitch) >= 5:
            last_motion = g[-1].t
            if g[-1].pitch >= 25 and g[-1].pitch > g[0].pitch:
                launches.append(g)
    for a, b in pairwise(launches):
        if 0.5 <= b[0].t - a[-1].t <= 3.5 and (_run(a, True) or _run(b, True)):
            return "rally_continues", "repeated_high_launch"


def filter_continuation(tape, calls, removed):
    """Preserve proposal order, release clocks, confirmed and manual decisions."""
    kept, excluded = [], list(removed)
    for q in calls:
        result = _reason(tape, q)
        if result:
            reason, check = result
            excluded.append(dict(q, reason=reason, check=check))
        else:
            kept.append(q)
    return kept, sorted(excluded, key=lambda q: q["availableAt"])
