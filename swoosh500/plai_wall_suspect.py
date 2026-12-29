"""Withhold a weak corner finish after an unresolved mid-air turn.

A steep descent followed by a small climb can be a return, deflection or
bad range. When the entire cone is above the floor and there is no stereo
support there, a later low sighting cannot tell which contact came first.
Never award to the other side or infer a particular wall from these rays.
"""

from bisect import bisect_right
from itertools import pairwise
from math import isfinite, radians, tan


def _aloft(rows, i):
    p = rows[i]
    # Worst case for the virtual rig: centre 0.76 m, court diagonal from
    # net centre <11.4 m, and an extra degree for angular and mounting error.
    if 0.76 + 11.4 * tan(radians(min(0.0, p.pitch - 1.0))) < 0.25:
        return False
    before = rows[i - 6 : i + 1]
    after = rows[i : i + 6]
    path = before + after[1:]
    if any(isfinite(q.depth) for q in path):
        return False
    if any(
        b.t - a.t > 0.05
        or a.az * b.az <= 0
        or abs(b.az) >= abs(a.az)
        or abs(b.az - a.az) > 4
        for a, b in pairwise(path)
    ):
        return False
    return (
        before[0].pitch - p.pitch >= 5
        and after[-1].pitch - p.pitch >= 1
        and all(a.pitch > b.pitch for a, b in pairwise(before))
        and all(a.pitch <= b.pitch for a, b in pairwise(after))
    )


def suspect(tape, e):
    if (
        e.get("evidence") != "low_after_return"
        or "start" not in e
        or any(
            e.get(k)
            for k in (
                "confirmed",
                "manual",
                "impact",
                "scoreEligible",
                "serve",
                "weakServe",
            )
        )
    ):
        return False
    n = bisect_right(tape.ready, e["availableAt"])
    if not n or tape.times[n - 1] < e["t"]:
        return False
    rows = tape.through(max(e["start"], e["t"] - 1.5), e["t"])
    if not rows or e["t"] - rows[-1].t > 0.08:
        return False
    side = rows[-1].side
    if e["side"] != ("far" if side < 0 else "near"):
        return False
    j = len(rows) - 1
    while j and rows[j - 1].side == side and rows[j].t - rows[j - 1].t <= 0.3:
        j -= 1
    rows = rows[j:]
    # A late sighting at the back of a wide lane is context only, never
    # a certified bounce. Require multiple observed pairs on this side.
    corner = [
        q
        for q in rows
        if rows[-1].t - q.t <= 0.25
        and q.pitch <= -3
        and q.depth >= 6
        and abs(q.lateral) >= 3
        and q.lateral * q.az > 0
    ]
    if len(corner) < 2 or any(q.az * rows[-1].az <= 0 for q in rows):
        return False
    return any(
        _aloft(rows, i)
        for i in range(6, len(rows) - 5)
        if rows[i].t + 0.25 <= corner[0].t
        and abs(rows[i].az) > abs(rows[-1].az)
        and min(q.pitch for q in rows[:i]) > rows[i].pitch
    )


def filter_suspect(tape, calls, removed):
    kept, excluded = [], list(removed)
    for e in calls:
        if suspect(tape, e):
            excluded.append(dict(e, reason="airborne_uncertain", check="airborne_turn"))
        else:
            kept.append(e)
    return kept, sorted(excluded, key=lambda e: e["availableAt"])
