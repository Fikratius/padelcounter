"""A high return from the back must be separated from later rolling balls."""

from statistics import median

from .plai_phases import bursts
from .plai_rig_exchange import winner


def wall_return(tape):
    """First reacquisition is high, deep and already travelling towards net.

    Without the wall impact itself this is a hypothesis. Require a sustained
    stereo descent, no seen preceding floor bounce and no supported new lob.
    A low roll back under the net must not flip the winner.
    """
    for group in bursts(tape.rows):
        stereo = [p for p in group if p.depth > 0 and p.t - group[0].t < 1.3]
        if not stereo:
            continue
        first = stereo[0]
        t = first.t
        if t - group[0].t > 0.5:
            continue
        flight = [p for p in stereo if p.t - t < 0.75]
        if len(flight) < 6:
            continue
        opening = median(p.depth for p in flight[:3])
        closing = median(p.depth for p in flight[-3:])
        if (
            opening < 6.5
            or median(p.height for p in flight[:3]) < 1.5
            or opening - closing < 1.5
            or min(p.height for p in flight) >= 1.25
        ):
            continue
        if any(q.pitch <= 0 for q in tape.through(t - 1, t)):
            continue
        ready = tape.release(t + 2.5)
        if ready is None:
            continue
        # A quick volley may cross before the low-roll window opens.
        if any(
            q.side != first.side and q.pitch > 12 for q in tape.through(t, t + 0.75)
        ):
            continue
        tail = tape.through(t + 0.75, t + 2.5)
        if len(tail) < 5 or any(p.pitch > 12 for p in tail):
            continue
        prior = tape.through(t - 6, t - 1)
        if sum(q.side != first.side for q in prior) < 5:
            continue
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(-first.side),
            "evidence": "high_rebound_then_roll",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
