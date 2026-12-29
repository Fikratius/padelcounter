"""A low continuous sweep toward a blind edge, with a delayed no-reply check."""

from .plai_phases import bursts
from .plai_rig_exchange import winner

WAIT = 2.3


def _outward_tail(group):
    """Clip at reversals and discontinuities instead of bridging a lost ball."""
    last = group[-1]
    points = [last]
    for p in group[-2::-1]:
        q = points[-1]
        if (
            last.t - p.t > 0.7
            or q.t - p.t > 0.13
            or p.az * last.az <= 0
            or abs(p.az - q.az) > 12
            or abs(p.pitch - q.pitch) > 7
            or abs(p.az) > abs(q.az) + 1.0
        ):
            break
        points.append(p)
    return points[::-1]


def recover(tape):
    """A provisional exit on the receiving half, never a certified contact.

    The outer bearings are often monocular. Require coherent angular motion,
    either reaching the edge of coverage or dropping sharply before it. A
    few low detections in that same sector can be a continuation of a roll.
    A sustained reply or a rising flight vetoes the decision.
    """
    for group in bursts(tape.rows):
        last = group[-1]
        if abs(last.az) < 65 or last.pitch > 5:
            continue
        ready = tape.release(last.t + WAIT)
        if ready is None:
            continue
        track = _outward_tail(group)
        if len(track) < 5 or last.t - track[0].t < 0.12:
            continue
        descent = max(q.pitch for q in track) - last.pitch
        span = abs(last.az) - abs(track[0].az)
        if abs(last.az) < 75 and not (last.pitch < -12 and descent > 15):
            continue
        if span < 8 and descent < 6:
            continue
        before = tape.through(last.t - 7, track[0].t)[:-1]
        # Without a supported crossing, an outgoing shot can still be live.
        # Require a low final sweep below camera height as well as range
        # support earlier in the rally. A single low outlier is insufficient.
        if sum(q.side != last.side for q in before) < 4 and (
            sum(q.depth > 3 for q in before) < 4 or sum(q.pitch < 0 for q in track) < 3
        ):
            continue
        if len(before) < 12 or sum(q.pitch > 15 for q in before) < 2:
            continue
        tail = tape.through(last.t, last.t + WAIT)[1:]
        if len(tail) > 6 or any(q.pitch > 8 for q in tail):
            continue
        if sum(q.side != last.side or abs(q.az - last.az) > 20 for q in tail) > 1:
            continue
        yield {
            "t": last.t,
            "start": before[0].t,
            "availableAt": ready,
            "side": winner(last.side),
            "evidence": "low_edge_exit",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
