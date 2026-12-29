"""Short high descents following a low reception in a visible exchange."""

from collections import deque

from .plai_phases import bursts
from .plai_rig_exchange import winner


def recover(tape):
    """A high volley fragment is weak alone. Require two supporting flights.

    Demand an inbound stereo approach to the net, an immediate descent on
    the other side and, after a gap, a steeply falling short track on the
    original half. The camera cannot prove a failed shot or a net contact.
    """
    groups = deque(maxlen=3)
    for group in bursts(tape.rows):
        groups.append(group)
        if len(groups) != 3:
            continue
        approach, low, high = groups
        first, last = high[0], high[-1]
        if (
            low[-1].side == last.side
            or approach[-1].side != last.side
            or len(high) < 2
            or first.pitch < 25
            or last.t - first.t > 0.25
            or first.pitch - last.pitch < 4
            or (first.pitch - last.pitch) / (last.t - first.t) < 70
        ):
            continue
        if (
            len(low) < 3
            or not 0.6 <= first.t - low[-1].t <= 2
            or low[0].pitch - low[-1].pitch < 7
            or low[-1].pitch > 6
            or low[0].t - approach[-1].t > 0.5
            or approach[-1].pitch < 20
        ):
            continue
        incoming = [p for p in approach if p.depth > 0 and approach[-1].t - p.t < 0.5]
        if (
            len(incoming) < 5
            or incoming[-1].depth > 2
            or incoming[0].depth - incoming[-1].depth < 2
        ):
            continue
        t = last.t
        ready = tape.release(t + 2)
        if ready is None or tape.through(t, t + 2)[1:]:
            continue
        yield {
            "t": t,
            "start": incoming[0].t,
            "availableAt": ready,
            "side": winner(last.side),
            "evidence": "short_overhead_after_reception",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
