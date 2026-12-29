"""Recover a short, unreturned flight after a sustained camera silence.

These are side hypotheses. A low terminal ray alone is neither a measured
floor contact nor a reason to score. Require corroboration in the previous
track and never infer a return from interpolated bearings.
"""

from itertools import pairwise
from math import hypot, isfinite

from .plai_phases import bursts
from .plai_rig_exchange import winner

WAIT = 2.6


def _continuous(track):
    # At the seam a ball can move several hundred degrees per second.
    # Reject instantaneous jumps, including a switch to a spare ball.
    return all(
        hypot(b.pitch - a.pitch, b.az - a.az) <= 3 + 360 * (b.t - a.t)
        for a, b in pairwise(track)
    )


def _motion(previous, tail, history):
    if len(previous) < 4 or len(tail) < 5:
        return
    first, stop = previous[0], previous[-1]
    a, b = tail[0], tail[-1]
    gap = a.t - stop.t
    if (
        b.t - a.t < 0.12
        or stop.t - first.t < 0.09
        or gap > 2.6
        or not _continuous(tail)
        or not _continuous(previous)
    ):
        return
    measured = [q for q in tail if isfinite(q.depth)]
    bottom = min(q.pitch for q in tail)
    if stop.side == b.side:
        # A lone side handling a ball is not a rally. Both arcs follow
        # an exchange seen on the opposite side before the final effort.
        if (
            len(history) < 12
            or sum(q.side != b.side for q in history) < 3
            or max(q.pitch for q in previous) < 18
        ):
            return
        if (
            gap < 1.6
            and a.pitch - b.pitch > 12
            and b.pitch < -3
            and max(q.pitch for q in tail) < 17
            and abs(a.az - stop.az) < 40
        ):
            return "unanswered_low_drop"
        if (
            a.pitch > 17
            and b.pitch > 15
            and bottom < 2
            and len(measured) >= 4
            and max(q.depth for q in measured) - min(q.depth for q in measured) > 1.2
        ):
            return "unanswered_rebound"
        return

    # A low recovery attempt on the other half precedes a descending
    # stereo track. Keep a long gap only with a deep final observation.
    if (
        a.pitch - b.pitch > 4
        and b.pitch < 5
        and stop.pitch < -4
        and len(measured) >= 3
        and first.pitch - stop.pitch >= 10
        and bottom > -3
        and (gap <= 1.5 or min(q.depth for q in measured) > 5)
    ):
        return "unanswered_descent"
    if gap > 0.8:
        return
    inbound = [q for q in previous if isfinite(q.depth)]
    if (
        len(inbound) >= 3
        and inbound[0].depth - inbound[-1].depth > 1
        and inbound[-1].depth < 2.4
        and gap < 0.6
    ):
        # A measured approach to the net followed by a fast descent on
        # the receiving side, or a low skid moving in from the sideline.
        if (
            a.pitch - b.pitch > 15
            and stop.pitch - first.pitch > 10
            and measured
            and measured[-1].depth > 6.5
            and bottom > 0
            and abs(a.az) > 30
        ):
            return "unanswered_drive"
        if (
            max(q.pitch for q in tail) < 2
            and bottom < -6
            and abs(a.az) > 35
            and abs(a.az) - abs(b.az) > 6
            and abs(a.az - stop.az) < 30
        ):
            return "unanswered_skid"
    # A wide descent followed by a high stereo approach on the opposite
    # half. Only support a loss if it disappears without crossing back.
    if (
        b.pitch > 32
        and b.pitch - a.pitch > 13
        and first.pitch - stop.pitch > 14
        and abs(stop.az) > 45
        and len(measured) >= 3
        and measured[0].depth - measured[-1].depth > 0.5
    ):
        return "unanswered_lift"


def recover(tape):
    previous = []
    for group in bursts(tape.rows):
        prior, previous = previous, group
        last = group[-1]
        t = last.t
        ready = tape.release(t + WAIT)
        if ready is None or tape.through(t, t + WAIT)[1:]:
            continue
        history = tape.through(t - 6, group[0].t)[:-1]
        if not history:
            continue
        evidence = _motion(prior, group, history)
        if evidence:
            yield {
                "t": t,
                "start": history[0].t,
                "availableAt": ready,
                "side": winner(last.side),
                "evidence": evidence,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
