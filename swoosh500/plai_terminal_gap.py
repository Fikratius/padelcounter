"""Tentative endings after an established exchange in four net-mounted views.

The last visible ball need not be the last stroke. Distinguish an own-half
drop and a stalled near-net track from a high wide exit. In every case wait
for the camera clock, rejecting a live reply or an incomplete buffer.
"""

from itertools import pairwise
from math import isfinite, radians, tan
from statistics import median

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _net(track, history):
    first, last = track[0], track[-1]
    if len(track) < 10 or last.t - first.t < 0.4:
        return
    i = min(range(len(track)), key=lambda n: track[n].pitch)
    bottom = track[i]
    fall, rise = track[: i + 1], track[i:]
    if len(fall) < 4 or len(rise) < 5:
        return
    # From a peripheral lens a lob that never makes it across the net
    # drops below the camera horizon, then retreats on the original half.
    # Require the preceding lift on this half and a single smooth dip.
    launch = [q for q in history if first.t - q.t <= 2]
    if (
        len(launch) >= 4
        and all(q.side == first.side for q in launch[-4:])
        and launch[-1].pitch > 25
        and launch[-1].pitch - launch[-4].pitch > 10
        and first.pitch > 25
        and bottom.pitch < -8
        and last.pitch > 8
        and min(abs(p.az) for p in track) > 20
        and all(p.az * bottom.az > 0 for p in track)
        and abs(bottom.az) > 45
        and abs(first.az) + 15 < abs(bottom.az)
        and abs(last.az) + 5 < abs(bottom.az)
        and all(x.pitch > y.pitch for x, y in pairwise(fall))
        and all(x.pitch < y.pitch for x, y in pairwise(rise))
        and all(y.t - x.t < 0.12 for x, y in pairwise(track))
    ):
        return bottom.t, "own_half_lift"
    # A stereo descent beside the net followed by a low lateral sweep
    # that settles near camera height, with no onward trajectory.
    stereo = [p for p in fall if isfinite(p.depth)]
    late = [p for p in rise if last.t - p.t <= 0.5]
    if (
        len(stereo) >= 3
        and max(p.depth for p in stereo) < 2
        and stereo[0].pitch - stereo[-1].pitch > 10
        and stereo[-1].height < 1.2
        and abs(bottom.az) > 40
        and abs(bottom.az - first.az) > 45
        and bottom.pitch < 0
        and last.t - bottom.t > 0.6
        and len(late) >= 7
        and late[-1].t - late[0].t >= 0.35
        and max(abs(p.pitch) for p in late) < 5
        and max(p.az for p in late) - min(p.az for p in late) < 5
        and abs(late[-1].az) + 5 < abs(bottom.az)
    ):
        return bottom.t, "stalled_near_net"


def _wide(track):
    """Estimate a possible crossing of the net plane after a wide exit.

    At approximately fixed lateral offset cot(|azimuth|) is proportional
    to distance from that plane. Use measured secants to estimate time
    to it. Do not interpret that time as a measured wall or net impact.
    """
    first, last = track[0], track[-1]
    if (
        len(track) < 6
        or last.t - first.t < 0.2
        or not 55 < abs(last.az) < 90
        or last.pitch < 18
        or last.pitch - first.pitch < 7
        or any(p.az * last.az <= 0 or not 40 < abs(p.az) < 90 for p in track)
    ):
        return
    # A delayed final glint cannot supply velocity across an occlusion.
    # Accept it as corroboration only in the same angular neighbourhood.
    anchor = last
    if last.t - track[-2].t >= 0.2:
        anchor = track[-2]
        if abs(last.az - anchor.az) > 4 or abs(last.pitch - anchor.pitch) > 4:
            return

    def cot(q):
        return 1 / tan(radians(abs(q.az)))

    points = [q for q in track if 0.08 < anchor.t - q.t < 0.28]
    if len(points) < 3 or any(abs(q.az) >= abs(anchor.az) for q in points):
        return
    rates = [(cot(q) - cot(anchor)) / (anchor.t - q.t) for q in points]
    speed = median(rates)
    # Reject fast cross-court drives and nearly stationary fragments.
    if not 0.4 < speed < 2 or max(rates) > 2 * min(rates):
        return
    remaining = cot(anchor) / speed
    if remaining > 0.6:
        return
    return max(last.t, anchor.t + remaining), "wide_fade"


def _exchange(history, half):
    # Do not let a cluster of static spots or an isolated service toss
    # establish a rally. A sustained opposing flight and earlier sightings
    # on the receiving half must precede the terminal track.
    if len(history) < 15 or sum(isfinite(p.depth) for p in history) < 3:
        return False
    if sum(p.side == half for p in history) < 3:
        return False
    return any(
        g[0].side != half
        and len(g) >= 4
        and g[-1].t - g[0].t >= 0.1
        and max(p.pitch for p in g) - min(p.pitch for p in g) > 8
        for g in bursts(history)
    )


def recover(tape):
    """Propose an unconfirmed side using only frames available by its deadline."""
    proposals = []
    for track in bursts(tape.rows):
        if len(track) < 6:
            continue
        first, last = track[0], track[-1]
        history = tape.through(last.t - 7, first.t)[:-1]
        result = _net(track, history) or _wide(track)
        if not result or not _exchange(history, first.side):
            continue
        at, evidence = result
        wait = 1.0 if evidence == "own_half_lift" else 2.4
        until = max(at, last.t) + wait
        ready = tape.release(until)
        if ready is None:
            continue
        tail = tape.through(last.t, until)[1:]
        if len(tail) > 3 or any(q.pitch > 12 or isfinite(q.depth) for q in tail):
            continue
        proposals.append(
            {
                "t": at,
                "side": winner(first.side),
                "evidence": evidence,
                "availableAt": ready,
                "start": history[0].t,
                "lastSeen": last.t,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
        )
    return sorted(proposals, key=lambda event: event["availableAt"])
