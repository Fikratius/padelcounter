"""Veto weak point proposals during ball collection and pre-service passes.

Use only past camera bearings and observed player positions. A slow exchange
is not proof of a loose ball, so do not apply this to contact-based calls,
long exchanges or incomplete player histories.
"""

import json
import math
from collections import deque

import numpy as np

from .plai_phases import WEAK, bursts
from .plai_rig_exchange import bearing

WINDOW = 3.5
MAX_RALLY = 8
PITCH = 32
WALK = 1.0
SPRINT = 2.0
PARTNER_WINDOW = 1.5


def _distances(a, b):
    """Match two unordered pairs by shortest total travel, without filling gaps."""
    if not a or not b:
        return ()
    if len(a) == len(b) == 2:
        straight = (math.dist(a[0], b[0]), math.dist(a[1], b[1]))
        crossed = (math.dist(a[0], b[1]), math.dist(a[1], b[0]))
        return min(straight, crossed, key=sum)
    return (min(math.dist(p, q) for p in a for q in b),)


def _walking(players):
    """At 5 Hz compare positions over 0.4 s. Ignore implausible identity jumps."""
    speeds = []
    for (start, initial), (end, final) in zip(players, players[2:]):
        dt = end - start
        if not 0.35 <= dt <= 0.45:
            continue
        for side in (-1, 1):
            speeds.extend(
                d / dt for d in _distances(initial[side], final[side]) if d <= 6 * dt
            )
    if len(speeds) < 30:
        return False
    typical, fast = np.percentile(speeds, [75, 95])
    return typical < WALK and fast < SPRINT


def _partners(players, flight):
    """Low single-side transfer as one partner walks up and the other stays deep."""
    if len(flight) < 15 or len({s for s, _ in flight}) != 1:
        return False
    side = flight[-1][0]
    if max(p for _, p in flight) > 15:
        return False
    pairs = [
        sorted(abs(y - 10) for x, y in xy[side])
        for t, xy in players
        if len(xy[side]) == 2
    ]
    if len(pairs) < 5:
        return False
    forward, back = pairs[-1]
    return (
        pairs[0][0] > 5
        and pairs[0][0] - forward > 1
        and back > 6.5
        and back > pairs[0][1] + 0.25
    )


def _attacking_exchange(track):
    """Slow feet can accompany a fast volley. Look for a supported return.

    A pass over the net and a lone glint cannot establish a reply. Require
    three sustained runs on alternating halves, two elevated arcs, a low
    approach, and independent depth support on at least one arc.
    """
    parts = [
        arc for arc in bursts(track) if len(arc) >= 3 and arc[-1].t - arc[0].t >= 0.06
    ]
    for a, b, c in zip(parts, parts[1:], parts[2:], strict=False):
        if (
            a[0].side != c[0].side
            or b[0].side == c[0].side
            or max(b[0].t - a[-1].t, c[0].t - b[-1].t) > 0.62
            or c[-1].t - a[0].t < 1.1
            or track[-1].t - c[-1].t > 1.1
        ):
            continue
        arcs = (a, b, c)
        if (
            max(q.pitch for q in b) > 10
            and sum(max(q.pitch for q in arc) > 15 for arc in arcs) >= 2
            and min(q.pitch for arc in arcs for q in arc) < -2
            and any(sum(math.isfinite(q.depth) for q in arc) >= 2 for arc in arcs)
            and sum(
                max(q.pitch for q in arc) - min(q.pitch for q in arc) > 8
                for arc in arcs
            )
            >= 2
        ):
            return True
    return False


def handling(rows, event):
    if (
        event["evidence"] not in WEAK
        or event.get("start") is None
        or event["t"] - event["start"] > MAX_RALLY
    ):
        return None
    players, flight, track = [], [], []
    t = event["t"]
    for row in rows:
        if not t - WINDOW <= row["t"] <= t or row["readyAt"] > event["availableAt"]:
            continue
        b = bearing(row["t"], row["candidates"])
        if b is not None:
            flight.append((row["t"], (b.side, b.pitch)))
            track.append(b)
        packet = row.get("players")
        if (
            packet
            and packet["readyAt"] <= event["availableAt"]
            and t - WINDOW <= packet["t"] <= t
        ):
            sides = {
                side: [
                    p["xy"]
                    for p in packet["players"]
                    if p["observed"] and p["side"] == side
                ]
                for side in (-1, 1)
            }
            players.append((packet["t"], sides))
    if len(flight) < 10:
        return None
    if (
        max(b[1] for _, b in flight) < PITCH
        and _walking(players)
        and not _attacking_exchange(track)
    ):
        return "walking"
    if event["evidence"] == "low_after_return" and _partners(
        [(at, xy) for at, xy in players if at >= t - PARTNER_WINDOW],
        [b for at, b in flight if at >= t - PARTNER_WINDOW],
    ):
        return "partner_handoff"


def filter_feeds(optical, calls, excluded):
    """Process chronological calls with a bounded history of quartet packets."""
    if not calls:
        return [], list(excluded)
    kept, removed = [], list(excluded)
    window = deque()
    with optical.open() as f:
        next(f)
        packets = map(json.loads, f)
        row = next(packets, None)
        for e in calls:
            t = e["t"]
            while row is not None and row["t"] <= t:
                if row["t"] >= t - WINDOW:
                    window.append(row)
                row = next(packets, None)
            while window and window[0]["t"] < t - WINDOW:
                window.popleft()
            reason = handling(window, e)
            if reason:
                removed.append(dict(e, reason="low_feed", check=reason))
            else:
                kept.append(e)
    return kept, sorted(removed, key=lambda q: q["availableAt"])
