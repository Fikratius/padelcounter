"""Veto weak exchange endings whose last flight resembles ball handling.

Only measured quartet bearings are used. Never upgrade a handoff to a point,
consume a subsequent proposal or change the winner of an observed contact.
"""

import math
from bisect import bisect_right
from itertools import pairwise

from .plai_phases import bursts

WINDOW = 4.5
WEAK = {
    "lost_flight",
    "low_after_return",
    "quiet_after_exchange",
    "deep_reception",
    "lateral_low",
}


def _stereo(arc):
    return [p for p in arc if math.isfinite(p.depth) and math.isfinite(p.height)]


def _loft(src, dst):
    """Slow, high central pass. Protect ground returns and deep attacking lobs."""
    if len(src) < 4 or len(dst) < 4:
        return False
    transit = dst[0].t - src[-1].t
    return (
        src[-1].depth + dst[0].depth < 12 * transit
        and src[0].depth - src[-1].depth > 1
        and dst[-1].depth - dst[0].depth > 1
        and src[-1].height - src[0].height > 0.5
        and dst[0].height - dst[-1].height > 0.5
        and min(p.height for p in src) > 0.7
        and max(p.height for p in src) > 2
        and max(p.height for p in dst) > 2
        and max(p.depth for p in dst) < 8
        and max(abs(p.lateral) for p in dst) < 2.5
    )


def _disconnected(arcs):
    """Do not treat two incompatible fragments as an attacking return."""
    first, last = arcs[-2:]
    src, dst = _stereo(first), _stereo(last)
    if len(dst) < 3:
        return None
    gap = last[0].t - first[-1].t
    if first[-1].side == last[0].side:
        # A deep ball rolling across the back line and a separate track
        # can jump several metres in one frame. Keep coherent low returns.
        if gap < 0.36 or len(src) < 2 or min(p.depth for p in dst) < 5:
            return None
        if max(p.pitch for p in first + last) < 0 and any(
            abs(a.depth - b.depth) > 1 + 50 * (b.t - a.t) for a, b in pairwise(src)
        ):
            return "broken_low_track"
        # Repeated short, shallow arcs staying deep on the same flank
        # without any sustained opposing flight in the entire window.
        if (
            len(src) >= 4
            and len(dst) >= 4
            and all(g[0].side == last[0].side for g in arcs)
            and min(p.depth for p in src) > 5
            and max(p.pitch for p in first + last) < 10
            and min(p.height for p in src + dst) > 0.8
            and all(p.lateral * src[0].lateral > 0 for p in src + dst)
            and max(p.depth for p in src + dst) - min(p.depth for p in src + dst) < 2.5
        ):
            return "same_flank_handling"
        return None
    # A low rolling track exits near a post. The opposite arc appears
    # high in the middle, descending well short of the service line.
    if (
        gap > 0.35
        and len(src) >= 4
        and len(dst) >= 4
        and abs(first[-1].az) > 50
        and abs(last[0].az) < 20
        and max(p.pitch for p in first) < 10
        and src[-1].height < 0.9
        and dst[0].height > 1.5
        and min(p.height for p in dst) < 0.4
        and max(p.depth for p in dst) < 6
    ):
        return "post_to_centre"
    # An out-and-back pass beside a post is seen in only one lens on
    # the other half. Neither low arc has a supported elevated return.
    if (
        not src
        and first[-1].t - first[0].t > 0.6
        and min(abs(p.az) for p in first) > 30
        and min(abs(first[0].az), abs(first[-1].az)) > 60
        and all(p.az * last[0].az > 0 for p in first)
        and max(p.pitch for p in first + last) < 10
        and min(p.depth for p in dst) > 4
        and max(p.height for p in dst) < 1
    ):
        return "post_pass"
    return None


def _net_pickup(arcs):
    # A lingering object just above the tape, a short pass, then a detached
    # monocular speck on the other flank. No flight links the speck to the pass.
    held, toss, edge = arcs[-3:]
    a, b = _stereo(held), _stereo(toss)
    return (
        held[0].side != toss[0].side == edge[0].side
        and len(a) >= 4
        and len(b) >= 4
        and a[-1].t - a[0].t >= 0.5
        and max(p.depth for p in a) < 1.5
        and max(p.pitch for p in held) - min(p.pitch for p in held) < 5
        and max(p.depth for p in b) < 3
        and edge[0].t - toss[-1].t > 0.75
        and not _stereo(edge)
        and min(abs(p.az) for p in edge) > 60
        and max(p.pitch for p in edge) < 0
        and toss[-1].az * edge[0].az < 0
    )


def _repeat_handling(arcs, evidence):
    """Distinguish multiple loose balls from one short rally near the tape."""
    if len(arcs) < 3:
        return None
    if evidence == "low_edge_exit":
        return "pickup_by_net" if _net_pickup(arcs) else None
    if evidence not in ("lost_flight", "low_after_return"):
        return None
    first, mid, last = arcs[-3:]
    a, b, c = map(_stereo, (first, mid, last))
    if len(a) < 3 or len(b) < 3 or len(c) < 4:
        return None
    pause = c[0].t - b[-1].t
    if first[0].side == mid[0].side == last[0].side:
        # A grounded ball, then a separate below-net arc travelling across
        # the same service box. No approach to the net between them.
        if (
            pause > 0.75
            and min(p.depth for p in b + c) > 5
            and b[-1].height < 0.3
            and max(p.height for p in c) < 0.9
            and abs(c[-1].lateral - c[0].lateral) > 1.5
            and abs(c[-1].depth - c[0].depth) < 1
        ):
            return "low_sideways_pass"
    elif first[0].side == mid[0].side:
        # Repeated tosses from a compact, high area close to the net and
        # a slow central transfer. A drive from depth fails this guard.
        if (
            pause > 0
            and (b[-1].depth + c[0].depth) / pause < 7
            and max(p.depth for p in a + b) < 3
            and min(p.height for p in a + b) > 1.5
            and mid[-1].pitch - mid[0].pitch > 10
            and c[0].height - c[-1].height > 1
            and max(p.depth for p in c) < 5
            and max(abs(p.lateral) for p in c) < 1.5
        ):
            return "short_central_toss"
    # A lob is still descending near the net across the court. After a
    # gap the only remaining track rises nearly vertically near the
    # baseline on the original side. Do not join it to the first ball.
    elif (
        first[0].side == last[0].side
        and pause > 0.75
        and first[-1].pitch > 30
        and b[0].height - b[-1].height > 0.5
        and min(p.height for p in b) > 1.2
        and max(p.depth for p in b) < 3
        and min(p.depth for p in c) > 6
        and c[0].height < 0.9
        and c[-1].height - c[0].height > 0.35
        and max(p.az for p in last) - min(p.az for p in last) < 3
        and max(p.depth for p in c) - min(p.depth for p in c) < 1.5
    ):
        return "separate_rising_ball"
    return None


def handling(track, event, *, check_repeats=False):
    """Test for a detached pickup, lateral toss or short lofted pass."""
    if (
        event.get("confirmed")
        or event.get("scoreEligible")
        or event.get("start") is None
        or (
            event["evidence"] not in WEAK
            and not (check_repeats and event["evidence"] == "low_edge_exit")
        )
    ):
        return None
    arcs = [g for g in bursts(track) if len(g) >= 3]
    if len(arcs) < 2:
        return None
    last = arcs[-1]
    if event["t"] - last[-1].t > 0.15:
        return None
    if check_repeats:
        repeat = _repeat_handling(arcs, event["evidence"])
        if repeat or event["evidence"] == "low_edge_exit":
            return repeat
    reason = _disconnected(arcs)
    if reason:
        return reason
    prev = next((g for g in reversed(arcs) if g[-1].side != last[0].side), None)
    if not prev:
        return None
    gap = last[0].t - prev[-1].t
    src, dst = _stereo(prev), _stereo(last)
    duration = event["t"] - event["start"]
    # A detached low tail with depth support near the tape, or a low
    # pass that reappears at the edge of one lens below the horizon.
    if gap > 0.35 and max(p.pitch for p in last) < 6:
        if (
            len(dst) >= 3
            and len(src) >= 3
            and src[-1].depth + dst[0].depth < 5 * (dst[0].t - src[-1].t)
            and max(p.depth for p in dst) < 4
            and max(p.height for p in dst) < 0.95
        ):
            return "shallow_pickup"
        if (
            not dst
            and last[-1].t - last[0].t >= 0.15
            and len(src) >= 4
            and max(p.height for p in src) < 1.4
            and min(p.pitch for p in last) < -5
            and min(abs(p.az) for p in last) > 45
        ):
            return "low_edge_pass"
    # The earlier flight lost stereo and the next stereo track starts late,
    # drops close to the net and ends below camera level.
    if (
        duration < 4
        and not src
        and len(dst) >= 3
        and dst[0].t - prev[-1].t > 0.75
        and max(p.depth for p in dst) < 2.7
        and last[-1].pitch < -5
    ):
        return "detached_pickup"
    if duration < 4 and _loft(src, dst):
        return "short_lofted_pass"
    # A low glint followed much later by a transverse mid-height arc.
    if (
        gap > 0.6
        and max(p.pitch for p in prev) < 0
        and len(dst) >= 10
        and min(p.height for p in dst) > 0.65
        and max(p.depth for p in dst) - min(p.depth for p in dst) < 2.5
        and abs(dst[0].lateral - dst[-1].lateral) > 1.5
    ):
        return "lateral_toss"
    # A later high, bearing-only fragment need not belong to the
    # earlier grounded track on this side. Do not join them as a rally.
    if gap > 1.5 and not dst and len(src) >= 4 and min(p.pitch for p in last) > 10:
        same = _stereo(arcs[-2])
        if (
            len(same) >= 4
            and arcs[-2][-1].side == last[0].side
            and last[0].t - same[-1].t > 0.5
            and min(p.height for p in same) < 0.8
            and max(p.height for p in same) < 1.5
            and max(p.depth for p in same) - min(p.depth for p in same) < 2.5
        ):
            return "detached_toss"
    return None


def filter_spares(tape, calls, excluded, *, check_repeats=False):
    """Use raw bearings delivered by each deadline and retain the audit trail."""
    kept, removed = [], list(excluded)
    for e in calls:
        i = bisect_right(tape.ready, e["availableAt"])
        end = min(e["t"], tape.times[i - 1]) if i else None
        rows = tape.through(e["t"] - WINDOW, end) if i else []
        reason = handling(rows, e, check_repeats=check_repeats)
        if reason:
            removed.append(dict(e, reason="low_feed", check=reason))
        else:
            kept.append(e)
    return kept, sorted(removed, key=lambda q: q["availableAt"])
