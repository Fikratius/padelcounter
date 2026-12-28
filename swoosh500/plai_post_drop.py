"""Provisional receiver-side identity checks across lost net-post tracks."""

from itertools import pairwise
from math import isfinite
from statistics import median

from .plai_phases import bursts
from .plai_rig_exchange import winner


def handoff(previous, track):
    """An opposite half alone does not demonstrate a supported reply.

    Use the final angular sweep towards a post, checking that the new
    monoscopic track is both low and incomplete. A measured rebound or
    a receiving-side stereo track defeats this hypothesis.
    """
    if len(previous) < 4 or len(track) < 4:
        return
    tip, first, end = previous[-1], track[0], track[-1]
    gap = first.t - tip.t
    if tip.side == first.side or gap > 1 or tip.pitch < 15:
        return
    if any(isfinite(p.depth) or tip.az * p.az <= 0 for p in track):
        return
    # Reject isolated angle jumps and slow sideline handling. Look only
    # at recent motion since the last volley may have reversed direction.
    edge = [p for p in previous if p.t >= tip.t - 0.2]
    if (
        len(edge) < 3
        or median((abs(b.az) - abs(a.az)) / (b.t - a.t) for a, b in pairwise(edge)) < 30
    ):
        return
    if any(b.t - a.t > 0.15 for a, b in pairwise(track)):
        return
    high = max(p.pitch for p in track)
    # A later dip must not erase a real bounce earlier in this track.
    low = first.pitch
    rise = 0
    for p in track:
        low = min(low, p.pitch)
        rise = max(rise, p.pitch - low)
    duration = end.t - first.t
    if (
        duration <= 0.5
        and abs(tip.az) >= 45
        and min(abs(p.az) for p in track) >= 40
        and high <= 12
        and first.pitch - end.pitch >= 4
        and end.pitch < 4
        and rise < 2
    ):
        return "unsupported_post_drop"
    # A long blind interval, followed by a fresh low arc deep inside
    # the post's azimuth, may indicate an unseen side-wall rebound.
    if (
        gap > 0.5
        and abs(tip.az) >= 65
        and abs(first.az) < 40
        and first.pitch < 0
        and 0.25 <= duration <= 1
        and high <= 3
        and high - max(first.pitch, end.pitch) >= 1.5
        and end.pitch < 0
    ):
        return "detached_low_arc"


def recover(tape):
    for previous, track in pairwise(bursts(tape.rows)):
        evidence = handoff(previous, track)
        if not evidence:
            continue
        tip, end = previous[-1], track[-1]
        deadline = end.t + 1.6
        ready = tape.release(deadline)
        if ready is None:
            continue
        follow = tape.through(end.t, deadline)[1:]
        if (follow and follow[0].t - end.t < 0.5) or any(
            p.side != end.side or p.pitch >= 12 for p in follow
        ):
            continue
        if len(follow) > 8:
            continue
        prior = tape.through(tip.t - 5, tip.t)
        if (len(prior) < 20 or sum(q.side != tip.side for q in prior) < 4) and min(
            len(previous), len(track)
        ) < 10:
            continue
        yield {
            "t": track[0].t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(tip.side),
            "evidence": evidence,
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
