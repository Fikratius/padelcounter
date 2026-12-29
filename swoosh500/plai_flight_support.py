"""Use late player observations without changing the initial flight latch.

A long exchange can end below the tape without the long angular tail
expected by the flight-only judge. Require both pairs on court and repeated
changes of half. A missing player is never evidence that play stopped.
"""

import json
from bisect import bisect_right

from .plai_phases import bursts
from .plai_rig_exchange import winner
from .plai_rig_flight import hypothesis
from .plai_rig_quick import candidates


def formations(optical):
    """Record only complete, contemporaneous observations of both pairs."""
    with optical.open() as stream:
        for row in map(json.loads, stream):
            packet = row.get("players")
            if not packet:
                continue
            sides = sorted(p["side"] for p in packet["players"] if p["observed"])
            if sides == [-1, -1, 1, 1]:
                yield max(row["readyAt"], packet["readyAt"])


def settled(times, at):
    """Four complete 5 Hz packets in the second before the ending."""
    i = bisect_right(times, at)
    return i >= 4 and times[i - 4] >= at - 1 and times[i - 1] - times[i - 4] >= 0.55


def rising_reply(tape, event):
    """A low stop followed by a rising shot and a visible crossing."""
    if event["evidence"] != "steep_stop":
        return False
    i = bisect_right(tape.ready, event["availableAt"])
    if not i:
        return False
    after = tape.through(event["t"] + 0.2, tape.times[i - 1])
    for arc in bursts(after):
        if len(arc) < 3 or winner(arc[0].side) != event["side"]:
            continue
        if arc[-1].pitch < 15 or arc[-1].pitch - arc[0].pitch < 8:
            continue
        if any(
            p.t > arc[-1].t and p.side != arc[-1].side and p.pitch > 0 for p in after
        ):
            return True
    return False


def low_tail(tape, q):
    """A second short, falling trace below the camera on the same half.

    A broken low approach can leave more than five observations within
    the stop window. Require both the flight and grouping judges to agree.
    """
    t = q["t"]
    for p in tape.through(t - 1, t - 0.3):
        if p.pitch >= -8 or winner(p.side) != q["side"]:
            continue
        choice = hypothesis(tape.through(p.t - 5, p.t))
        if not choice or choice[1] != "steep_stop" or choice[0] != p.side:
            continue
        ready = tape.release(p.t + choice[2])
        if ready is None or ready > q["availableAt"]:
            continue
        tail = tape.through(p.t, p.t + choice[2])[1:]
        if not (5 <= len(tail) <= 8 and tail[0].t - p.t >= 0.3):
            continue
        if any(r.side != p.side or r.pitch >= 0 for r in tail):
            continue
        first = next(bursts(tail))
        if len(first) >= 3 and first[-1].pitch < first[0].pitch - 4:
            return dict(q, t=p.t, evidence="low_reappearance", traceEnd=t)


def supplemental(optical, tape, times, latched):
    if len(times) < 4:
        return
    for q in candidates(optical):
        if (
            q["evidence"] != "low_after_return"
            or q["availableAt"] < latched
            or q["start"] < latched
            or q["t"] - q["start"] < 3
            or q["depthTicks"] < 3
            or q.get("serve")
            or q.get("weakServe")
            or not settled(times, q["t"])
        ):
            continue
        if q["halves"] >= 4:
            yield dict(q, latePlayers=True)
        elif q["halves"] == 3:
            drop = low_tail(tape, q)
            if drop and drop["t"] >= q["start"] and settled(times, drop["t"]):
                yield dict(drop, latePlayers=True)
