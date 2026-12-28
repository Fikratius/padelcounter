"""A high lob can leave both pairs' fields of view and reappear descending.

This is a tentative out call. Neither the unseen apex nor a wall contact
is reconstructed. Require motion on both sides of the blind interval.
"""

from itertools import pairwise

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _renewed(track):
    low = track[0].pitch
    for p in track:
        low = min(low, p.pitch)
        if p.pitch - low > 5:
            return True
    return False


def recover(tape):
    for before, after in pairwise(bursts(tape.rows)):
        launch, first, last = before[-1], after[0], after[-1]
        if first.side == launch.side or not 0.45 <= first.t - launch.t <= 1.6:
            continue
        rising = [p for p in before if launch.t - p.t <= 0.35]
        if len(rising) < 4 or launch.pitch < 30 or launch.pitch - rising[0].pitch < 10:
            continue
        if any(b.pitch < a.pitch - 2 for a, b in pairwise(rising)):
            continue
        if len(after) < 6 or first.pitch < 24 or first.pitch - last.pitch < 15:
            continue
        # Exclude lateral departures, visible low bounces and fresh lifts.
        if (
            first.az * last.az <= 0
            or abs(first.az) - abs(last.az) < 6
            or last.pitch > 12
            or min(p.pitch for p in after) < -3
            or any(b.t - a.t > 0.2 for a, b in pairwise(after))
        ):
            continue
        if _renewed(after):
            continue
        t = last.t
        ready = tape.release(t + 1.7)
        if ready is None:
            continue
        tail = tape.through(t, t + 1.7)[1:]
        if len(tail) > 2 or any(p.side != last.side or p.pitch > 10 for p in tail):
            continue
        # A lob after an exchange, not a lone toss at the service line.
        prior = tape.through(launch.t - 8, rising[0].t)
        if sum(p.side == first.side for p in prior) < 5:
            continue
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(-last.side),
            "evidence": "descending_lob_after_gap",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
