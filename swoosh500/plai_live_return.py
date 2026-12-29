"""Review weak endings against new shots and compact ball handling.

All clocks are capture/release times of the quartet. Neither a burst on its
own nor a player's motion peak proves play has stopped. Never change a winner
or wait past a proposal's existing deadline.
"""

import math
from bisect import bisect_right
from itertools import pairwise

from .plai_phases import bursts
from .plai_ray_conflict import MARGIN_M, MAX_GAP, SPEED_MPS

WEAK = {"lost_flight", "interrupted_return", "low_after_return", "quiet_after_exchange"}


def _depth(arc):
    return [
        p
        for p in arc
        if p.depth > 0 and math.isfinite(p.depth) and math.isfinite(p.height)
    ]


def _crossing(later):
    """A sustained elevated shot and a descending arrival on the opposite side."""
    for a, b in pairwise(later):
        if a[0].side == b[0].side or b[0].t - a[-1].t > 0.6:
            continue
        src, dst = _depth(a), _depth(b)
        if len(src) < 4 or len(dst) < 4:
            continue
        if (
            a[-1].pitch > 20
            and b[0].pitch > 10
            and b[0].pitch - b[-1].pitch > 8
            and dst[-1].depth - dst[0].depth > 1
            and min(p.depth for p in dst) < 4
        ):
            return True
    return False


def _reset(arcs, later):
    """Two detached low tracks in the same deep lane, straddling a pass."""
    if (
        not later
        or not arcs
        or later[0][0].side == arcs[-1][0].side
        or max(p.pitch for g in arcs for p in g) > 20
        or max(p.pitch for g in later for p in g) >= 12
    ):
        return False
    # Look for a separate low ball reappearing around the original position.
    # Reject a coherent new return, especially one rising towards the net.
    for i, g in enumerate(arcs):
        a = _depth(g)
        if len(a) < 4 or min(p.depth for p in a) < 6 or max(p.height for p in a) > 1.2:
            continue
        for j, h in enumerate(arcs[i + 1 :] + later[:1], start=i + 1):
            if h[0].side != g[0].side or h[0].t - g[-1].t < 1:
                continue
            b = _depth(h)
            if (
                len(b) < 4
                or min(p.depth for p in b) < 6
                or max(p.height for p in b) > 1.2
            ):
                continue
            if max(p.lateral for p in a + b) - min(p.lateral for p in a + b) > 1.0:
                continue
            # Require a distinct flight between the two lane observations.
            # A lone glint cannot supply the intervening crossing.
            if any(
                v[0].side != g[0].side and len(_depth(v)) >= 4 for v in arcs[i + 1 : j]
            ):
                return True
    return False


def _single_pass(arcs):
    """Do not score a second point from one high pass after a just-issued call."""
    flights = [g for g in arcs if len(_depth(g)) >= 4]
    if len(flights) < 2:
        return False
    a, b = flights[:2]
    if any(g[0].side != b[0].side and g[0].t > b[-1].t for g in arcs):
        return False
    src, dst = _depth(a), _depth(b)
    return (
        a[0].side != b[0].side
        and b[0].t - a[-1].t < 1
        and a[-1].pitch > 30
        and src[0].depth - src[-1].depth > 1
        and src[-1].height - src[0].height > 0.8
        and dst[-1].depth - dst[0].depth > 0.7
        and dst[0].height > 1.5
    )


def _roll(arcs, later):
    """One-lens troughs in a sideways roll and a detached deep service drop."""
    if not arcs or not later or len({g[0].side for g in arcs + later}) != 1:
        return False
    a, b = arcs[-1], later[0]
    src, dst = _depth(a), _depth(b)
    return (
        len(src) >= 2
        and len(dst) >= 4
        and b[0].t - a[-1].t > 1
        and max(p.pitch for p in a) < 0
        and max(p.height for p in src) < 0.5
        and abs(a[0].az - a[-1].az) > 20
        and abs(b[0].az - a[-1].az) > 30
        and min(p.depth for p in dst) > 5
        and dst[0].height - min(p.height for p in dst) > 0.5
        and max(p.az for p in b) - min(p.az for p in b) < 5
    )


def _broken_descent(arcs):
    """Do not score a low disappearance from an unreachable last range."""
    if not arcs:
        return False
    pairs = _depth(arcs[-1])
    if len(pairs) < 4:
        return False
    start, low, end = pairs[0], pairs[-2], pairs[-1]
    dt = end.t - low.t
    return (
        0 < dt <= MAX_GAP
        and arcs[-1][-1].t - end.t <= MAX_GAP
        and start.height - low.height > 0.5
        and low.height < 0.8
        and low.depth > start.depth
        and low.depth - end.depth > MARGIN_M + SPEED_MPS * dt
    )


def _lift_and_reply(arcs, later):
    """A low pickup rises and the opposite half shows multiple moving arcs.

    A single detached pass can be ball handling. Require two returning
    trajectories with stereo progression before the current deadline.
    """
    if not arcs:
        return False
    arc = arcs[-1]
    if arc[-1].pitch < 12 or min(p.pitch for p in arc) >= 0:
        return False
    returns = 0
    for other in later:
        if other[0].side == arc[-1].side:
            continue
        pairs = _depth(other)
        if (
            len(pairs) >= 4
            and pairs[0].depth - pairs[-1].depth >= 1
            and max(p.height for p in pairs) > 0.9
        ):
            returns += 1
    return returns >= 2


def _reason(tape, q, prev):
    if any(q.get(k) for k in ("confirmed", "scoreEligible", "impact", "manual")):
        return
    kind = q["evidence"]
    if kind not in WEAK | {"angular_floor_tail", "angular_double_bounce"}:
        return
    i = bisect_right(tape.ready, q["availableAt"])
    t = q["t"]
    if not i or tape.times[i - 1] < t:
        return
    after = tape.through(t + 0.25, tape.times[i - 1])
    later = [g for g in bursts(after) if len(g) >= 5]
    if kind in WEAK and _crossing(later):
        return "rally_continues", "high_exchange"
    if kind == "angular_floor_tail" and prev and t - prev["t"] <= 6:
        # Allow the previous ball to roll out. An angular floor turn alone
        # on a single subsequent loft cannot establish a second exchange.
        between = [g for g in bursts(tape.through(prev["t"] + 0.8, t)) if len(g) >= 4]
        if _single_pass(between):
            return "low_feed", "single_pass"
    arcs = [g for g in bursts(tape.through(t - 5, t)) if len(g) >= 4]
    if kind in WEAK and arcs and t - arcs[-1][-1].t <= MAX_GAP:
        if _broken_descent(arcs):
            return "airborne_uncertain", "range_jump"
        if _lift_and_reply(arcs, later):
            return "rally_continues", "repeated_reply"
    if kind in ("lost_flight", "low_after_return") and _reset(arcs, later):
        return "low_feed", "stationary_lane"
    if kind == "angular_double_bounce" and q.get("monoTarget") and _roll(arcs, later):
        return "low_feed", "detached_drop"


def filter_returns(tape, calls, removed):
    """Vet released proposals in publication order, preserving the audit trail."""
    kept, excluded = [], list(removed)
    for q in calls:
        result = _reason(tape, q, kept[-1] if kept else None)
        if result:
            reason, check = result
            excluded.append(dict(q, reason=reason, check=check))
        else:
            kept.append(q)
    return kept, sorted(excluded, key=lambda q: q["availableAt"])
