"""Withhold loose-ball sequences and suspect service bounces from the quartet.

Only provisional calls can be removed. An apparent reset does not establish
a first fault and cannot by itself award the next point as a double fault.
"""

from bisect import bisect_right

from .plai_near_stop import _players
from .plai_phases import bursts


def _toss(arc):
    """An above-waist lift from close to the tape, with modest approach speed."""
    pts = [p for p in arc if p.depth > 0]
    if len(pts) < 3 or arc[-1].pitch - arc[0].pitch < 15:
        return False
    a, b = pts[0], pts[-1]
    return (
        all(p.depth < 4 and p.height > 1 and p.lateral * a.lateral > 0 for p in pts)
        and 2 < (a.depth - b.depth) / (b.t - a.t) < 10
        and b.height > a.height
        and abs(b.lateral - a.lateral) < 0.5
    )


def _tosses(arcs):
    """Both partners send balls in succession, without a measured reply."""
    if len(arcs) < 3:
        return False
    first, last = arcs[-2:]
    if first[0].side != last[0].side or last[0].t - first[-1].t > 1.5:
        return False
    if not (_toss(first) and _toss(last)):
        return False
    a, b = (next(p for p in g if p.depth > 0) for g in (first, last))
    if a.lateral * b.lateral >= 0 or abs(a.lateral - b.lateral) < 1.5:
        return False
    # Require another independent lift before this pair. A descending
    # fragment across the net is compatible, a rising reply is not.
    for g in reversed(arcs[:-2]):
        if last[-1].t - g[0].t > 4:
            break
        if g[0].side == a.side:
            return _toss(g)
        if g[-1].pitch >= g[0].pitch:
            break
    return False


def _raised_turn(arcs, turn):
    """A single crossing with the claimed first bounce bracketed above floor."""
    if not turn or len(arcs) != 2:
        return False
    launch, arrival = arcs
    if launch[0].side == arrival[0].side or arrival[0].t - launch[-1].t > 0.5:
        return False
    pts = [p for p in arrival if abs(p.t - turn) <= 0.1 and p.depth > 0]
    return (
        len(pts) >= 3
        and pts[0].t < turn < pts[-1].t
        and any(abs(p.t - turn) < 1e-5 for p in pts)
        and min(p.height for p in pts) > 0.2
        and pts[0].depth > pts[-1].depth
    )


def _reset(optical, event, side, end):
    """The back player advances, then returns behind the service line.

    Require both receivers to remain deep and the partner to keep the same
    net lane across all three stages. No second serve needs to be observed.
    """
    start = event["start"]
    phases = {-1: [[], [], []], 1: [[], [], []]}
    for t, players in _players(optical, start - 1, end, event["availableAt"]):
        team = sorted(
            (abs(y - 10), x - 5)
            for p in players
            if p["side"] == side
            for x, y in [p["xy"]]
        )
        other = [p["xy"] for p in players if p["side"] == -side]
        if len(team) != 2 or len(other) != 2:
            continue
        (front, lane), (back, _) = team
        if front > 4 or abs(lane) < 0.5:
            continue
        if (
            min(abs(y - 10) for _, y in other) < 6
            or (other[0][0] - 5) * (other[1][0] - 5) >= 0
        ):
            continue
        before, advance, after = phases[1 if lane > 0 else -1]
        if t <= start and back > 7.5:
            before.append(t)
        elif start < t < event["t"] and back < 6.75:
            advance.append(t)
        elif t > event["t"] and back > 7.5:
            after.append(t)
    return any(
        all(len(g) >= 3 and g[-1] - g[0] >= 0.35 for g in chain)
        and end - chain[-1][-1] < 0.5
        for chain in phases.values()
    )


def _check(tape, optical, e):
    kind = e.get("evidence")
    if kind not in ("interrupted_return", "angular_double_bounce"):
        return
    if e.get("start") is None or any(
        e.get(k) for k in ("manual", "confirmed", "scoreEligible", "impact")
    ):
        return
    i = bisect_right(tape.ready, e["availableAt"])
    if not i or tape.times[i - 1] < e["t"]:
        return
    end = tape.times[i - 1]
    arcs = [g for g in bursts(tape.through(e["start"], e["t"])) if len(g) >= 3]
    if not arcs or e["t"] - arcs[-1][-1].t > 0.1:
        return
    if kind == "interrupted_return":
        if _tosses(arcs):
            return "paired_loose_tosses"
    elif e.get("monoTarget") and _raised_turn(arcs, e.get("firstTurn")):
        side = arcs[0][0].side
        if any(p.side == side for p in tape.through(e["t"], end)):
            return
        if _reset(optical, e, side, end):
            return "raised_turn_service_reset"


def filter_handling(tape, optical, calls, removed):
    """Preserve original release times and the audit record for every veto."""
    kept, excluded = [], list(removed)
    for e in calls:
        reason = _check(tape, optical, e)
        if reason:
            excluded.append(dict(e, reason="one_side_handling", check=reason))
        else:
            kept.append(e)
    return kept, sorted(excluded, key=lambda e: e["availableAt"])
