"""Reassess a weak last sighting without rewinding the score or joining two balls."""

from bisect import bisect_right

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _discontinuity(a, b):
    tip, start = a[-1], b[0]
    if (
        len(a) < 4
        or len(b) < 4
        or tip.side == start.side
        or not 0.05 <= start.t - tip.t <= 0.55
        or b[-1].t - start.t > 0.5
    ):
        return
    x = [p for p in a if p.depth > 0 and p.t >= tip.t - 0.35]
    y = [p for p in b if p.depth > 0 and p.t <= start.t + 0.35]
    if len(y) < 4:
        return
    first, last = y[0], y[-1]
    # Leaving past a post then already rolling back on the other side.
    if (
        abs(tip.az) > 60
        and abs(tip.az) - abs(a[0].az) > 15
        and tip.az * first.az < 0
        and max(p.pitch for p in a) < 12
        and min(p.depth for p in y) > 1.5
        and max(p.height for p in y) < 0.8
        and first.depth - last.depth > 0.2
    ):
        return "detached_reversal"
    # Even a straight path would require a fast reversal from a receding
    # flight. This is a warning about identity, not a physical speed limit.
    if (
        len(x) >= 4
        and x[-1].depth - x[0].depth > 0.4
        and first.depth > 4
        and first.height >= last.height
        and x[-1].depth + first.depth > 28 * (first.t - x[-1].t)
    ):
        return "detached_crossing"


def reconsider(tape, event):
    """Use only the captured prefix available at the original decision."""
    if (
        event["evidence"] not in ("lost_flight", "low_after_return")
        or event.get("confirmed")
        or event.get("scoreEligible")
    ):
        return event
    t = event["t"]
    i = bisect_right(tape.ready, event["availableAt"])
    if (
        not i
        or tape.times[i - 1] < t + 1.5
        or len(tape.through(t, tape.times[i - 1])) != 1
    ):
        return event
    parts = list(bursts(tape.through(t - 3, t)))
    if (
        len(parts) < 2
        or parts[-1][-1].t != t
        or event["side"] != winner(parts[-1][-1].side)
    ):
        return event
    reason = _discontinuity(*parts[-2:])
    if not reason:
        return event
    return {
        "t": t,
        "start": event["start"],
        "availableAt": event["availableAt"],
        "evidence": reason,
        "side": winner(parts[-2][-1].side),
        "previousEvidence": event["evidence"],
        "previousSide": event["side"],
        "confidence": "review",
        "confirmed": False,
        "scoreEligible": False,
    }
