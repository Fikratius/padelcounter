"""Delayed review of matched low arcs at the limits of quartet coverage.

Angles are measured in the net frame. Falling below camera height is evidence
for a low path, not a measured floor or net contact.
"""

import itertools

from .plai_phases import bursts
from .plai_rig_exchange import winner

WAIT = 1.7


def _track(group):
    """Follow a contiguous tail in one sector. Preserve direction changes."""
    last = group[-1]
    chain = [last]
    for p in reversed(group[:-1]):
        q = chain[-1]
        dt = q.t - p.t
        if (
            last.t - p.t > 0.45
            or dt > 0.14
            or p.az * last.az <= 0
            or max(abs(p.pitch - q.pitch), abs(p.az - q.az)) > 4 + 150 * dt
        ):
            break
        chain.append(p)
    return chain[::-1]


def _motion(track, before):
    first, last = track[0], track[-1]
    approach = []
    q = first
    for p in reversed(before):
        if (
            p.side != last.side
            or p.az * last.az <= 0
            or last.t - p.t > 1.5
            or q.t - p.t > 0.75
            or abs(p.az - q.az) > 25
        ):
            break
        approach.append(p)
        q = p
    approach.reverse()
    sector = [p for p in approach if abs(p.az - last.az) < 25]
    span = max(p.az for p in track) - min(p.az for p in track)
    peak = max(p.pitch for p in track)
    # A prior descent, lift out of the low sector, then renewed fall. A
    # continuous downward roll does not supply the intermediate lift.
    if (
        last.pitch < -12
        and span < 15
        and peak - last.pitch > 12
        and sum(p.pitch < -5 for p in track) >= 3
        and sum(p.pitch < min(-5, peak - 6) for p in sector) >= 2
        and len(sector) >= 5
        and sector[0].pitch > 0
        and sector[-1].pitch < 0
    ):
        return "low_rebound_drop"

    # A fast outward sweep changes direction below camera height. The
    # return must head back towards centre and remain low.
    if (
        abs(last.az) > 50
        and abs(first.az) - abs(last.az) > 3
        and first.pitch < -3
        and peak < 3
        and last.pitch - first.pitch > 2
        and len(approach) >= 4
        and abs(approach[-1].az) - abs(approach[0].az) > 10
        and sum(p.pitch > 8 and last.t - p.t < 1 for p in approach) >= 2
    ):
        return "low_post_reversal"

    # An outward sweep crests and then drops sharply to net height at
    # the seam. Ignore simple pass-throughs already travelling down.
    if (
        abs(last.az) > 70
        and abs(last.az) - abs(first.az) > 10
        and abs(last.pitch) < 6
        and peak > 10
        and peak - first.pitch > 3
        and peak - last.pitch > 8
        and all(abs(p.az) <= abs(q.az) + 1 for p, q in itertools.pairwise(track))
    ):
        return "post_crest"


def recover(tape):
    for group in bursts(tape.rows):
        last = group[-1]
        if abs(last.az) < 35 or last.pitch > 6:
            continue
        track = _track(group)
        if len(track) < 5 or last.t - track[0].t < 0.12:
            continue
        ready = tape.release(last.t + WAIT)
        if ready is None or tape.through(last.t, last.t + WAIT)[1:]:
            continue
        before = tape.through(last.t - 7, track[0].t)[:-1]
        if (
            len(before) < 12
            or sum(q.side != last.side for q in before) < 3
            or sum(q.pitch > 15 for q in before) < 2
        ):
            continue
        evidence = _motion(track, before)
        if evidence:
            yield {
                "t": last.t,
                "start": before[0].t,
                "availableAt": ready,
                "side": winner(last.side),
                "evidence": evidence,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
