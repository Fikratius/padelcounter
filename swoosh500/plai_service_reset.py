"""Veto an ambiguous opening when all four players reset in the same boxes.

Only the observed formations and incoming flight available at the existing
publication deadline are used. Never infer a first or double fault from this.
"""

import json
from bisect import bisect_right
from collections import deque

from .plai_phases import bursts


def _diagonal(tape, event):
    if (
        event["evidence"] not in {"lateral_low", "low_after_return", "lost_flight"}
        or not event.get("weakServe")
        or event.get("halves") != 2
        or any(event.get(k) for k in ("confirmed", "manual", "impact", "scoreEligible"))
        or not 0 < event["t"] - event["start"] <= 3
    ):
        return
    i = bisect_right(tape.ready, event["availableAt"])
    if not i or tape.times[i - 1] < event["t"] + 2:
        return
    groups = list(bursts(tape.through(event["start"], event["t"])))
    if len(groups) != 2:
        return
    a, b = groups
    side = a[0].side
    path = [p for p in a if p.depth > 0]
    if (
        len(path) < 4
        or side == b[0].side
        or len(b) < 4
        or b[0].t - a[-1].t > 0.6
        or path[0].depth < 6
        or path[-1].depth > 3.5
        or max(p.height for p in path) > 1.6
        or path[0].lateral * path[-1].lateral >= 0
        or any(p.az * path[-1].lateral <= 0 for p in b[:4])
    ):
        return
    # A new flight could be a live reply. Only tolerate sustained sightings
    # confined to the receiver's back corner with a small angular spread.
    for group in bursts(
        p for p in tape.through(event["t"], tape.times[i - 1]) if p.t > event["t"]
    ):
        if len(group) < 4:
            continue
        depths = [p.depth for p in group if p.depth > 0]
        if (
            group[0].side == side
            or len(depths) < 2
            or min(depths) < 6
            or max(abs(p.pitch) for p in group) > 5
            or max(p.az for p in group) - min(p.az for p in group) > 10
            or min(p.az * path[-1].lateral for p in group) <= 0
        ):
            return
    return side


def _reset(rows, event, side):
    """Same partner stays forward as server approaches the net and backs up."""
    start, end = event["start"], event["t"]
    setups = {-1: [[], []], 1: [[], []]}
    advanced = []
    for row in rows:
        t = row["t"]
        if (
            t < start - 1.5
            or row["players"].get("t") != t
            or max(row["readyAt"], row["players"]["readyAt"]) > event["availableAt"]
        ):
            continue
        players = [p for p in row["players"]["players"] if p.get("observed") is True]
        team = sorted(
            (abs(p["xy"][1] - 10), p["xy"][0] - 5) for p in players if p["side"] == side
        )
        other = [p["xy"] for p in players if p["side"] == -side]
        if len(team) != 2 or len(other) != 2:
            continue
        (front, partner), (back, server) = team
        if front > 4.5 or abs(partner) < 1:
            continue
        lane = -1 if partner > 0 else 1
        if start < t < end + 2 and back < 5 and lane * server > 0:
            advanced.append((lane, t))
        if (
            back < 7
            or lane * server < 1
            or min(abs(y - 10) for x, y in other) < 5
            or (other[0][0] - 5) * (other[1][0] - 5) >= 0
        ):
            continue
        if t <= start:
            setups[lane][0].append(t)
        elif t >= end + 1:
            setups[lane][1].append(t)
    for lane, (before, after) in setups.items():
        if (
            all(len(g) >= 3 and g[-1] - g[0] >= 0.35 for g in (before, after))
            and start - before[-1] <= 0.6
            and event["availableAt"] - after[-1] <= 0.8
            and sum(k == lane and before[-1] < t < after[0] for k, t in advanced) >= 2
        ):
            return True
    return False


def filter_resets(optical, tape, calls, removed):
    candidates = [(e, side) for e in calls if (side := _diagonal(tape, e))]
    if not candidates:
        return calls, removed
    excluded = list(removed)
    rejected = set()
    window = deque()
    with optical.open() as stream:
        next(stream)
        packets = map(json.loads, stream)
        row = next(packets, None)
        for event, side in candidates:
            while row and row["t"] <= event["availableAt"]:
                if row.get("players"):
                    window.append(row)
                row = next(packets, None)
            while window and window[0]["t"] < event["t"] - 4.5:
                window.popleft()
            if _reset(window, event, side):
                rejected.add(event["t"])
                excluded.append(
                    dict(event, reason="one_side_handling", check="service_box_reset")
                )
    return [e for e in calls if e["t"] not in rejected], sorted(
        excluded, key=lambda e: e["availableAt"]
    )
