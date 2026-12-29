"""Tentative endings after a retrieval or interrupted return.

Use only released quartet bearings. A change of camera half near a post
does not by itself prove a successful return. Require a sustained prior
exchange and a real confirmation interval, including empty exposures.
No contact time or surface is certified by these angular tests.
"""

from itertools import pairwise

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _turn(previous, track):
    """A low isolated angular turn near the edge of stereo overlap."""
    a, b = track[0], track[-1]
    if len(track) < 8 or any(p.depth > 0 or p.az * a.az <= 0 for p in track):
        return
    if min(abs(p.az) for p in track) < 20 or b.t - a.t < 0.35:
        return
    i = min(range(len(track)), key=lambda j: track[j].pitch)
    low = track[i]
    q = previous[-1]
    gap = a.t - q.t
    if low.pitch > 3 or len(previous) < 4:
        return
    if a.side == q.side:
        # A player chases the first descent. The second low sweep on the
        # same half turns upwards, with no high or opposite-side follow-up.
        az = [p.az for p in track]
        if (
            0.5 < gap < 1.8
            and a.az * q.az > 0
            and max(az) - min(az) > 8
            and min(a.pitch, b.pitch) - low.pitch > 4
            and max(p.pitch for p in track) < 14
            and i >= 4
            and len(track) - i >= 4
            and all(y.t - x.t <= 0.2 for x, y in pairwise(track))
            and all(y.pitch < x.pitch for x, y in pairwise(track[i - 3 : i + 1]))
            and all(y.pitch > x.pitch for x, y in pairwise(track[i : i + 4]))
        ):
            return low.t, a.side, "low_retrieval_turn", 1.8
        return
    if gap > 0.35 or abs(q.az) < 50 or a.az * q.az <= 0 or abs(a.az) < 50:
        return
    # The high attempt changes camera pair close to the post, bends
    # below the horizon and starts to retrace its path towards the net.
    # Treat that isolated recoil as a failed attempt by the sender.
    if (
        q.pitch > 20
        and a.pitch > 15
        and low.pitch < 0
        and b.pitch - low.pitch > 3
        and b.pitch < 6
        and i >= 4
        and len(track) - i >= 3
        and abs(a.az) - abs(low.az) > 10
        and abs(b.az) - abs(low.az) > 3
        and all(y.pitch < x.pitch for x, y in pairwise(track[: i + 1]))
        and all(y.pitch > x.pitch for x, y in pairwise(track[i:]))
    ):
        return low.t, q.side, "post_recoil", 2.3
    # A wide passing shot with a low trace on the receiving half. The
    # final departure still recedes from the post, with no return.
    end = track[-5:]
    if (
        len(track) >= 10
        and low.pitch < 2
        and b.pitch > 10
        and end[0].t > low.t
        and abs(end[0].az) - abs(b.az) > 6
        and all(
            y.t - x.t < 0.1 and abs(y.az) < abs(x.az) and y.pitch < x.pitch
            for x, y in pairwise(end)
        )
    ):
        return low.t, b.side, "wide_pass", 2.3


def _interrupted(previous, track):
    """A short descending fragment after a high flight across the net."""
    a, b = track[0], track[-1]
    launch = previous[-1]
    if a.side == launch.side or len(previous) < 4 or not 0.5 < a.t - launch.t < 2:
        return
    if (
        3 <= len(track) <= 5
        and launch.pitch > 20
        and a.pitch > 20
        and b.pitch > 5
        and a.pitch - b.pitch > 8
        and abs(a.az - b.az) < 5
        and not any(p.depth > 2 for p in track)
        and all(y.pitch < x.pitch and y.t - x.t < 0.09 for x, y in pairwise(track))
    ):
        # Too steep and brief to assert a deep reception on the other
        # half. The side is a tentative failed high return, not a bounce.
        return b.t, launch.side, "steep_interruption", 2.3
    depth = [p for p in track if p.depth > 0]
    if (
        len(track) >= 6
        and len(depth) >= 2
        and b.pitch > 35
        and a.pitch > 25
        and b.pitch - a.pitch > 8
        and max(p.az for p in track) - min(p.az for p in track) < 8
        and all(y.pitch > x.pitch and y.t - x.t < 0.15 for x, y in pairwise(track))
        and depth[-1].depth < depth[0].depth < 4
    ):
        return b.t, b.side, "interrupted_lift", 2.3


def recover(tape):
    """Return provisional decisions in order of actual camera availability."""
    proposals = []
    for prev, track in pairwise(bursts(tape.rows)):
        if len(track) < 3:
            continue
        result = _turn(prev, track) or _interrupted(prev, track)
        if not result:
            continue
        t, half, reason, wait = result
        first, last = track[0], track[-1]
        # A prolonged track after the turn could be a stationary object
        # or later play. Do not award an old low turn when it disappears.
        if last.t - t > 1.0:
            continue
        past = tape.through(first.t - 7, first.t)[:-1]
        if len(past) < 15 or sum(p.depth > 0 for p in past) < 3:
            continue
        sides = {g[0].side for g in bursts(past) if len(g) >= 4}
        if len(sides) < 2:
            continue
        deadline = last.t + wait
        ready = tape.release(deadline)
        if ready is None:
            continue
        after = tape.through(last.t, deadline)[1:]
        if reason == "interrupted_lift":
            # A low, disconnected peripheral trail cannot establish a
            # crossing of the narrow rising track. A high reply vetoes it.
            if (
                len(after) < 3
                or after[0].t - last.t < 0.4
                or any(
                    p.side == last.side
                    or p.pitch > 12
                    or p.depth > 0
                    or abs(p.az - last.az) < 40
                    for p in after
                )
            ):
                continue
        elif after:
            continue
        proposals.append(
            {
                "t": t,
                "start": past[0].t,
                "availableAt": ready,
                "lastSeen": last.t,
                "side": winner(half),
                "evidence": reason,
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
        )
    return sorted(proposals, key=lambda q: q["availableAt"])
