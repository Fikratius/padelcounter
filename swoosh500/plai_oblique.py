"""Provisional net loss on a steep diagonal after a sustained exchange.

An overhead may be the first visible part of a reply to a high lob.
Require metric descent *and* matching late bearings on that side.
The contact itself can be outside the lenses, so never certify it.
"""

import json
from itertools import pairwise
from math import hypot, radians, sqrt, tan

from .plai_net_path import HEIGHT, RADIUS, G, _impact
from .plai_phases import bursts
from .plai_rig_exchange import winner


def _diagonal(group):
    tip = group[-1]
    track = [p for p in group if tip.t - p.t <= 0.45]
    anchors = [p for p in track if p.depth > 0]
    if (
        len(track) < 8
        or len(anchors) < 3
        or anchors[0].height < 2
        or anchors[0].depth - anchors[-1].depth < 0.8
        or abs(anchors[0].lateral - anchors[-1].lateral) < 0.6
        or anchors[0].height - anchors[-1].height < 0.2
        or tip.t - anchors[-1].t > 0.24
        or tip.t - track[0].t < 0.2
        or abs(tip.az) < 50
        or anchors[0].az * tip.az >= 0
        or tip.pitch > 10
        or max(p.pitch for p in track) - tip.pitch < 12
        or any(b.t - a.t > 0.11 for a, b in pairwise(track))
    ):
        return
    # Reject a fit that relies on one range measurement or one final
    # monocular bearing. Removing the tip changes the time origin.
    full = _impact(track)
    if not full or full[0] != "projected_net_stop" or not 0.2 < full[2] < 0.8:
        return
    if full[1] > 0.10:
        return
    for i in range(len(track)):
        part = track[:i] + track[i + 1 :]
        fit = _impact(part)
        if (
            not fit
            or fit[0] != full[0]
            or abs(part[-1].t + fit[1] - tip.t - full[1]) > 0.02
            or abs(fit[2] - full[2]) > 0.06
        ):
            return
    return full


def _detached(later):
    """Veto unless a deep, rising mark cannot reach its reappearance.

    Bound vertical motion both in free flight and after a perfectly
    elastic floor bounce. A positive pitch puts the centre at least at
    lens height even without stereo. This does not rule out a new strike.
    """
    runs = list(bursts(later))
    if len(runs) != 2 or len(runs[0]) < 4 or len(runs[1]) < 2:
        return False
    first, last = runs[0][0], runs[0][-1]
    dt = last.t - first.t
    gap = runs[1][0].t - last.t
    if (
        not 0.12 < dt < 0.35
        or any(p.pitch < 1 for p in runs[1])
        or not all(4 < p.depth <= 10 and 0.4 < p.height < 1.3 for p in runs[0])
        or any(b.height <= a.height for a, b in pairwise(runs[0]))
    ):
        return False
    # Near the horizontal, five centimetres covers about 0.4 degrees
    # at seven metres. Expand both endpoint heights in the adverse direction.
    error = 0.05
    lo, hi = last.height - error, last.height + error
    v = (last.height - first.height) / dt - G * dt / 2
    slow, fast = v - 2 * error / dt, v + 2 * error / dt
    if slow < 0:
        return False
    earliest = (slow + sqrt(slow**2 + 2 * G * (lo - RADIUS))) / G
    speed = sqrt(fast**2 + 2 * G * (hi - RADIUS))
    rebound = RADIUS + speed * max(0, gap - earliest)
    flight = hi + fast * gap - G * gap**2 / 2
    return max(flight, rebound) < HEIGHT - error


def _player_trace(optical, later, at):
    """Both fragments must track one observed silhouette, with no future poses."""
    if optical is None:
        return False
    frames = []
    with optical.open() as stream:
        next(stream)
        for row in map(json.loads, stream):
            if row["readyAt"] > at:
                break
            poses = row.get("players")
            if not poses or poses["readyAt"] > at or poses["t"] < later[0].t - 0.12:
                continue
            xy = [
                p["xy"]
                for p in poses["players"]
                if p.get("observed") and p["side"] == later[0].side
            ]
            if xy:
                frames.append((poses["t"], xy))
    if not frames:
        return False
    matches, offsets = [], []
    for q in later:
        t, players = min(frames, key=lambda pair: abs(pair[0] - q.t))
        if abs(t - q.t) > 0.12:
            return False

        def offset(xy, az=q.az):
            return 5 + abs(xy[1] - 10) * tan(radians(az)) - xy[0]

        xy = min(players, key=lambda p: abs(offset(p)))
        depth = abs(xy[1] - 10)
        if abs(offset(xy)) > 0.65 or (q.depth > 0 and abs(q.depth - depth) > 1.5):
            return False
        matches.append((t, *xy))
        offsets.append(offset(xy))
    return max(offsets) - min(offsets) < 0.4 and all(
        hypot(x - u, y - v) <= 2.5 * (t - s) + 0.05
        for (s, u, v), (t, x, y) in pairwise(matches)
    )


def _quiet(tip, later, optical, at):
    if not later:
        return True
    # A detached background mark can reappear deep in the other half.
    # Require evidence it stays in one small angular patch for at least
    # half a second. A brief sighting alone could be a live return.
    return (
        later[0].t - tip.t >= 0.8
        and later[-1].t - later[0].t >= 0.5
        and _detached(later)
        and _player_trace(optical, later, at)
        and all(
            p.side != tip.side
            and p.pitch < 5
            and not 0 < p.depth < 4
            and not p.height > 1.4
            and abs(p.az - later[0].az) < 4
            and abs(p.pitch - later[0].pitch) < 4
            for p in later
        )
    )


def recover(tape, optical=None):
    for group in bursts(tape.rows):
        fit = _diagonal(group)
        if not fit:
            continue
        first, tip = group[0], group[-1]
        prior = tape.through(first.t - 6, first.t)[:-1]
        legs = [g for g in bursts(prior) if len(g) >= 3]
        # Do not infer a point from a single serve or a ball being passed.
        if (
            len(legs) < 3
            or legs[-1][0].side == tip.side
            or first.t - legs[-1][-1].t > 2.5
            or sum(a[0].side != b[0].side for a, b in pairwise(legs)) < 2
        ):
            continue
        deadline = tip.t + 2
        at = tape.release(deadline)
        if at is None or not _quiet(
            tip, tape.through(tip.t, deadline)[1:], optical, at
        ):
            continue
        yield {
            "t": tip.t + fit[1],
            "start": legs[0][0].t,
            "availableAt": at,
            "side": winner(tip.side),
            "evidence": "overhead_net_projection",
            "fitEnd": tip.t,
            "estimatedHeight": fit[2],
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
