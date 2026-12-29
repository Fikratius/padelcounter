"""Tentative endings from short fragments in the quartet's blind zones.

Keep the last *supported* ball as the candidate. A detached low fragment
alone can neither reverse the winner nor establish a new hit. Each check
waits for its complete observation window, even at the end of the file.
"""

from itertools import pairwise

from .plai_phases import bursts
from .plai_rig_exchange import winner

HIGH_WAIT = 2.0
WIDE_WAIT = 2.3
DEEP_WAIT = 1.75


def _interrupted_lift(tape, before, track):
    """Short descending return after a lift, then isolated low detections."""
    tip, first, last = before[-1], track[0], track[-1]
    if (
        tip.side == first.side
        or len(before) < 8
        or tip.pitch < 30
        or not 0.25 <= first.t - tip.t <= 1.2
        or first.pitch < 28
        or first.pitch - last.pitch < 5
        or last.t - first.t > 0.25
    ):
        return False
    # Don't mistake a fresh accelerating lob for a failed volley.
    if any(b.pitch - a.pitch > 2 for a, b in pairwise(track)):
        return False
    tail = tape.through(last.t, last.t + HIGH_WAIT)[1:]
    return (
        2 <= len(tail) <= 4
        and 0.25 <= tail[0].t - last.t <= 0.8
        and all(p.side != last.side and p.pitch < 12 for p in tail)
    )


def _stranded_wide(tape, prior, track):
    """An active exchange ends in a broad outward sweep toward a post."""
    first, last = track[0], track[-1]
    if (
        len(prior) < 18
        or last.t - first.t > 2
        or len(track) < 8
        or abs(last.az) < 60
        or abs(last.az) - abs(first.az) < 25
        or last.pitch > 12
        or max(p.pitch for p in track) < 12
    ):
        return False
    # A stray edge detection cannot establish outward motion.
    if sum(p.az * last.az > 0 and abs(p.az) > 45 for p in track) < 3:
        return False
    return not tape.through(last.t, last.t + WIDE_WAIT)[1:]


def _deep_drive(tape, before, track):
    """A low, fast flight crosses the net and disappears deep on reception.

    Demand stereo movement toward the net and a second depth track moving
    away, without a high arc. This does not certify a legal service bounce.
    """
    tip, first, last = before[-1], track[0], track[-1]
    if (
        tip.side == first.side
        or len(before) < 5
        or len(track) < 6
        or first.t - tip.t > 0.4
        or tip.pitch < 17
        or tip.az * first.az <= 0
        or first.pitch > 24
        or first.pitch - last.pitch < 3
        or last.pitch > 4
    ):
        return False
    launch = [p for p in before if p.depth > 0 and tip.t - p.t < 0.5]
    receive = [p for p in track if p.depth > 0]
    if len(launch) < 3 or len(receive) < 5:
        return False
    if launch[-1].depth > 2 or launch[0].depth - launch[-1].depth < 1.5:
        return False
    # Reject discontinuities and a sustained reverse trajectory.
    if any(b.t - a.t > 0.15 for a, b in pairwise(track)):
        return False
    if any(b.depth < a.depth - 1 for a, b in pairwise(receive)):
        return False
    a, b = receive[0], receive[-1]
    travel = b.depth - a.depth
    if not 5.5 < b.depth < 9 or travel < 2 or not 10 < travel / (b.t - a.t) < 35:
        return False
    tail = tape.through(last.t, last.t + DEEP_WAIT)[1:]
    return len(tail) <= 4 and all(p.side == last.side and p.pitch < 10 for p in tail)


def recover(tape):
    for before, track in pairwise(bursts(tape.rows)):
        if len(track) < 4:
            continue
        first, last = track[0], track[-1]
        prior = tape.through(last.t - 6, first.t)[:-1]
        if sum(p.side != last.side for p in prior) < 3:
            continue
        # Earliest deadline first. A longer wait must never displace a
        # decision already observable on a shorter input prefix.
        if _deep_drive(tape, before, track):
            kind, wait = "unanswered_deep_drive", DEEP_WAIT
        elif _interrupted_lift(tape, before, track):
            kind, wait = "interrupted_high_return", HIGH_WAIT
        elif _stranded_wide(tape, prior, track):
            kind, wait = "stranded_wide_sweep", WIDE_WAIT
        else:
            continue
        ready = tape.release(last.t + wait)
        if ready is not None:
            yield {
                "t": last.t,
                "start": prior[0].t,
                "availableAt": ready,
                "side": winner(last.side),
                "evidence": kind,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
