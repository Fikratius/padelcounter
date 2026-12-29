"""Provisional net loss after a received ball disappears near the floor.

Require an incoming crossing and reception measured in stereo. Fit only
the return, never the turn or the missing bounce. A second projection
from stereo alone must agree with the stereo plus monocular bearings.
"""

from itertools import pairwise

from .plai_net_path import _impact
from .plai_phases import bursts
from .plai_rig_exchange import winner
from .plai_stereo_plane import _intercept


def _return(group):
    tip = group[-1]
    if tip.pitch >= 0 or tip.depth > 0:
        return
    # Keep a single unbroken flight up to loss of the stereo overlap.
    start = len(group) - 1
    while start and tip.t - group[start - 1].t <= 0.5:
        if group[start].t - group[start - 1].t > 0.1:
            break
        start -= 1
    track = group[start:]
    anchors = [p for p in track if p.depth > 0]
    if (
        len(anchors) < 5
        or anchors[0].depth < 4
        or anchors[0].depth - anchors[-1].depth < 1.5
        or tip.t - anchors[-1].t > 0.25
        or sum(p.t > anchors[-1].t for p in track) < 2
    ):
        return
    full, stereo = _impact(track), _intercept(track)
    if (
        full
        and stereo
        and full[0] == "projected_net_stop"
        and stereo[0] == "stereo_low_net"
        and full[1] < 0.15
        and abs(full[1] - stereo[1]) < 0.08
        and min(full[2], stereo[2]) > 0.15
        and abs(full[2] - stereo[2]) < 0.18
    ):
        return start, full


def _received(incoming, received):
    # The preceding half must have sent a high ball towards the net.
    # Then require a descending track travelling deep into this half.
    if not incoming or not received or incoming[-1].side == received[0].side:
        return False
    a = [p for p in incoming if incoming[-1].t - p.t <= 0.4 and p.depth > 0]
    b = [p for p in received if p.t - received[0].t <= 0.5 and p.depth > 0]
    return (
        len(a) >= 4
        and len(b) >= 4
        and received[-1].t - received[0].t < 1.5
        and 0 < b[0].t - a[-1].t < 0.6
        and a[-1].depth + b[0].depth < 45 * (b[0].t - a[-1].t)
        and a[-1].depth < 2.5
        and a[0].depth - a[-1].depth > 1
        and a[-1].height > 1
        and b[0].height > 1
        and b[-1].depth > 4
        and b[-1].depth - b[0].depth > 1.5
        and b[0].height - b[-1].height > 0.2
    )


def recover(tape):
    for incoming, group in pairwise(bursts(tape.rows)):
        hit = _return(group)
        if not hit:
            continue
        split, fit = hit
        if not _received(incoming, group[:split]):
            continue
        tip = group[-1]
        deadline = tip.t + 2
        at = tape.release(deadline)
        if at is None:
            continue
        # A short detached low trace on the same half may be a loose ball.
        tail = tape.through(tip.t, deadline)[1:]
        if len(tail) > 4 or any(
            p.side != tip.side or p.pitch > 0 or p.depth > 0 for p in tail
        ):
            continue
        yield {
            "t": tip.t + fit[1],
            "start": incoming[0].t,
            "availableAt": at,
            "side": winner(tip.side),
            "evidence": "return_into_net",
            "fitEnd": tip.t,
            "estimatedHeight": fit[2],
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
