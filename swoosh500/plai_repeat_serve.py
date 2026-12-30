"""Withhold weak awards after a broken net crossing or repeated service setup.

These are ambiguity checks, not calls of first or double fault. Only use
the original quartet observations released by each proposal's deadline.
"""

import math
from bisect import bisect_right

from .plai_phases import bursts


def _stereo(arc):
    return [p for p in arc if math.isfinite(p.depth) and math.isfinite(p.height)]


def _approach(arc):
    """Sustained approach above the tape, ending close to the net."""
    return (
        len(arc) >= 4
        and min(p.height for p in arc) > 0.95
        and arc[-1].depth < 2
        and arc[0].depth - arc[-1].depth > 0.5
        and arc[0].depth - arc[-1].depth > 3 * (arc[-1].t - arc[0].t)
    )


def _broken_cross(arcs, after):
    """Two overlapping approaches on one half, then only a slow sub-net tip.

    The second approach starts farther from the net after the first has
    already passed that range. No receiver flight connects the two.
    Protect a continuous approach, follow-through or supported reply.
    """
    if len(arcs) < 3 or len(after) >= 3:
        return False
    first, second, tip = arcs[-3:]
    if any(p.side == tip[0].side for p in (*first, *second, *after)):
        return False
    a, b = _stereo(first), _stereo(second)
    return (
        _approach(a)
        and _approach(b)
        and b[0].depth - a[-1].depth > 0.35
        and abs(b[0].lateral - a[-1].lateral) < 0.5
        and b[0].t - a[-1].t < 1
        and 0.2 < tip[0].t - b[-1].t < 0.75
        and len(tip) >= 3
        and 0.03 < tip[-1].t - tip[0].t < 0.2
        and all(p.depth < 1 and p.height < 0.8 for p in tip)
        and tip[-1].height < tip[0].height
        and abs(tip[-1].depth - tip[0].depth) < 3 * (tip[-1].t - tip[0].t)
    )


def _same_box(arcs, after):
    """A diagonal delivery, single-lens reception and another low setup.

    Service preparation is ambiguous if a second low ball rises on the
    same flank behind the service line. A visible reply or stereo-supported
    receiving trajectory protects the ordinary point proposal.
    """
    if len(arcs) < 3:
        return False
    drop, launch, receipt = arcs[-3:]
    side = launch[0].side
    if (
        drop[0].side != side
        or receipt[0].side == side
        or len(receipt) < 4
        or _stereo(receipt)
        or receipt[0].t - launch[-1].t > 0.5
    ):
        return False
    outgoing = _stereo(launch)
    if len(outgoing) < 4:
        return False
    start, end = outgoing[0], outgoing[-1]
    if not (
        start.depth > 5
        and start.height < 1.5
        and end.depth < 3
        and start.depth - end.depth > 6 * (end.t - start.t)
        and abs(start.lateral) > 0.5
        and start.lateral * end.lateral < 0
        and all(p.az * start.lateral < 0 for p in receipt)
        and any(
            p.depth >= 6.5
            and p.height < 0.35
            and p.lateral * start.lateral > 0
            and 0 < start.t - p.t < 1
            for p in drop
        )
    ):
        return False
    # Ignore an isolated glint. Require quiet, then a short supported rise
    # near the server's original lane, not another shot through midcourt.
    if any(p.side != side or p.depth < 5 for p in _stereo(after)):
        return False
    runs = [g for g in bursts(after) if len(g) >= 3]
    if not runs or runs[0][0].t - receipt[-1].t < 1:
        return False
    for g in runs:
        if g[0].side != side or any(p.pitch > 5 for p in g):
            return False
    reset = _stereo(runs[-1])
    return (
        len(reset) >= 4
        and reset[0].depth >= 6.5
        and reset[0].height < 0.35
        and reset[-1].height - reset[0].height > 0.25
        and all(p.lateral * start.lateral > 0 for p in reset)
    )


def _backcourt_setup(arc, after):
    """Low handling behind the service line followed by a launch to the net.

    A long low ball on the same half can be a reset or a delayed serve.
    A projected net crossing cannot decide which ball is live. Preserve
    actual returns, including a later stereo flight on the opposite half.
    """
    support = _stereo(arc)
    if len(support) < 10:
        return False
    side = support[-1].side
    if any(p.side != side and math.isfinite(p.depth) for p in after):
        return False
    # Walk back from the launch. Never bridge a gap or a higher bounce.
    i = len(support)
    while i and support[i - 1].depth < 6.5:
        i -= 1
    approach = support[i:]
    if not (
        len(approach) >= 4
        and approach[-1].depth < 4
        and approach[0].depth - approach[-1].depth > 1.5
        and approach[-1].t - approach[0].t < 0.45
    ):
        return False
    end = i
    while i:
        a, b = support[i - 1], support[i]
        if a.depth < 6.5 or a.height > 0.9 or b.t - a.t > 0.35:
            break
        i -= 1
    setup = support[i:end]
    return (
        len(setup) >= 6
        and setup[-1].t - setup[0].t >= 1.0
        and min(p.height for p in setup) < 0.5
    )


def _check(tape, event):
    evidence = event["evidence"]
    if (
        evidence not in ("low_after_return", "lost_flight", "uncleared_net")
        or event.get("confirmed")
        or event.get("scoreEligible")
        or event.get("start") is None
    ):
        return None
    t = event["t"]
    i = bisect_right(tape.ready, event["availableAt"])
    if not i or tape.times[i - 1] < t + 1.5:
        return None
    arcs = list(bursts(tape.through(max(event["start"], t - 5), t)))
    if not arcs or t - arcs[-1][-1].t > 0.1:
        return None
    after = tape.through(math.nextafter(t, math.inf), tape.times[i - 1])
    if (
        evidence == "uncleared_net"
        and event.get("method") == "below_tape_projection"
        and not event.get("impact")
        and _backcourt_setup(arcs[-1], [p for p in after if p.t <= t + 1.5])
    ):
        return "backcourt_setup"
    if evidence == "low_after_return" and _broken_cross(arcs, after):
        return "unresolved_net_cross"
    if evidence == "lost_flight" and _same_box(arcs, after):
        return "same_box_reset"
    return None


def filter_replays(tape, calls, removed):
    """Retain the original proposal and its release time in the audit trail."""
    kept, excluded = [], list(removed)
    for event in calls:
        reason = _check(tape, event)
        if reason:
            excluded.append(dict(event, reason="one_side_handling", check=reason))
        else:
            kept.append(event)
    return kept, sorted(excluded, key=lambda e: e["availableAt"])
