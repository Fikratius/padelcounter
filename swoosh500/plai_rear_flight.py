"""Review a high lob that the receivers appear to leave alone.

Only the two end segments are trusted: the scale of a long flight can
change across the gap in the virtual rig. Never extrapolate through it
to claim glass contact. The receiving pair's behaviour is circumstantial
evidence, so this is a provisional completion, not a certified fault.
"""

import json
from itertools import pairwise
from math import expm1, hypot, radians, sqrt, tan

from .plai_phases import bursts
from .plai_rig_contact import DRAG
from .plai_rig_exchange import winner
from .plai_stereo_plane import RADIUS, G, _state


def _drop(group):
    """A descending lob is still high when lost; reject a turn back to the net."""
    a, b = group[0], group[-1]
    if (
        not 0.18 <= b.t - a.t <= 0.7
        or a.pitch < 25
        or a.pitch - b.pitch < 6
        or b.pitch < 8
        or abs(b.az) > 75
        or any(y.pitch > x.pitch + 1 or y.t - x.t > 0.11 for x, y in pairwise(group))
    ):
        return False
    pairs = [p for p in group if p.depth > 0]
    if len(pairs) < 5 or not b.depth > 0 or pairs[0].height - pairs[-1].height < 0.2:
        return False
    state = _state(group)
    if not state:
        return False
    depth, vx, _, _, height, vz = state
    return depth > 1.5 and vx > -1 and height > 1.5 and vz < -1.5


def _launch(group, clutter):
    """A measured high lift. Reject a possible receiving stroke in the gap."""
    tip = group[-1]
    pairs = [p for p in group if p.depth > 0 and tip.t - p.t <= 0.6]
    if (
        len(pairs) < 3
        or tip.pitch < 25
        or tip.pitch - pairs[0].pitch < 10
        or pairs[0].depth - pairs[-1].depth < 0.7
        or pairs[-1].height < 2
        or pairs[0].height >= pairs[-1].height
        or any(b.pitch < a.pitch - 1 for a, b in pairwise(group[-5:]))
    ):
        return False
    if not clutter:
        return True
    # A low, nearly fixed range fragment cannot follow the last rising
    # measurement even in free fall. Do not bridge an observed bounce.
    a = pairs[-1]
    first, last = clutter[0], clutter[-1]
    dt = first.t - a.t

    # Gravity makes a free-flight arc lie above the straight chord
    # connecting its endpoints. A monotonic track well below even that
    # envelope is inconsistent with an unassisted ball in flight.
    def deficit(p):
        x, y = p.t - first.t, last.t - p.t
        return (first.height * y + last.height * x) / (x + y) + G * x * y / 2 - p.height

    return (
        len(clutter) >= 3
        and all(p.depth > 0 and 0.35 < p.height < 1.2 for p in clutter)
        and max(p.depth for p in clutter) - min(p.depth for p in clutter) < 1
        and all(y.height >= x.height - 0.05 for x, y in pairwise(clutter))
        and a.height - G * dt**2 / 2 > first.height + 0.4
        and max(map(deficit, clutter[1:-1])) > 0.15
    )


def _short_flight(launch, group):
    """A coherent in-bounds descent overrides the behavioural cue.

    The arrival speed should be comparable to the mean speed between
    halves. Allow speed loss to drag and uncertainty in stereo depth.
    """
    depth, vx, lateral, vy, height, vz = _state(group)
    dt = (vz + sqrt(vz**2 + 2 * G * (height - RADIUS))) / G
    if depth + vx * dt >= 10 - RADIUS or abs(lateral + vy * dt) >= 5 - RADIUS:
        return False
    start = next(p for p in reversed(launch) if p.depth > 0)
    travel = group[-1].t - start.t
    # For linear drag k, integrating backwards from the landing half
    # gives displacement vx * expm1(k * travel) / k. Use the largest
    # assumed drag to get the lowest credible arrival velocity.
    k = max(DRAG)
    minimum = k * (depth + start.depth) / expm1(k * travel)
    return vx + 1.0 >= minimum


def _receivers(frames, tip):
    """Both defenders hold their ground; one covers the line of descent."""
    line = tan(radians(tip.az))
    positions = []
    for poses in frames:
        xy = sorted(
            p["xy"]
            for p in poses["players"]
            if p.get("observed") and p["side"] == tip.side
        )
        if len(xy) != 2:
            continue
        positions.append((poses["t"], xy))
    if (
        len(positions) < 5
        or positions[0][0] > tip.t - 0.15
        or positions[-1][0] < tip.t + 0.55
        or any(b[0] - a[0] > 0.42 for a, b in pairwise(positions))
    ):
        return False
    # Sorting by width is only safe when teammates remain separated.
    if any(right[0] - left[0] < 1 for _, (left, right) in positions):
        return False
    for i in (0, 1):
        x, y = positions[0][1][i]
        if any(hypot(a[i][0] - x, a[i][1] - y) > 1 for _, a in positions):
            return False
    return any(
        all(
            abs(a[i][0] - 5 - abs(a[i][1] - 10) * line) < 0.85
            and abs(a[i][1] - 10) + 1.2 >= tip.depth
            for _, a in positions
        )
        for i in (0, 1)
    )


def _candidates(tape):
    for group in bursts(tape.rows):
        if not _drop(group):
            continue
        first, tip = group[0], group[-1]
        end = tip.t + 2.2
        ready = tape.release(end)
        if ready is None or tape.through(tip.t, end)[1:]:
            continue
        prior = tape.through(first.t - 6, first.t)[:-1]
        legs = [g for g in bursts(prior) if len(g) >= 3]
        opposing = [g for g in legs if g[0].side != tip.side]
        if not opposing:
            continue
        launch = opposing[-1]
        if first.t - launch[-1].t > 1.8:
            continue
        play = [g for g in legs if g[0].t <= launch[0].t]
        gaps = [b[0].t - a[-1].t for a, b in pairwise(play) if a[0].side != b[0].side]
        if len(gaps) < 2 or min(gaps) > 0.5:
            continue
        extra = [p for p in prior if p.t > launch[-1].t]
        if any(p.side != tip.side for p in extra) or not _launch(launch, extra):
            continue
        if not _short_flight(launch, group):
            yield play[0][0].t, tip, ready


def recover(tape, optical):
    candidates = list(_candidates(tape))
    if not candidates:
        return
    with optical.open() as stream:
        next(stream)
        players = []
        for row in map(json.loads, stream):
            if row["readyAt"] > candidates[-1][2]:
                break
            poses = row.get("players")
            if (
                poses
                and poses["t"] == row["t"]
                and row["t"] <= poses["readyAt"] <= row["readyAt"]
            ):
                # The containing packet may be published after its payload.
                players.append(dict(poses, readyAt=row["readyAt"]))
    for start, tip, ready in candidates:
        frames = [
            p
            for p in players
            if tip.t - 0.4 <= p["t"] <= tip.t + 0.8 and p["readyAt"] <= ready
        ]
        if _receivers(frames, tip):
            yield {
                "t": tip.t,
                "start": start,
                "availableAt": ready,
                "side": winner(-tip.side),
                "evidence": "unplayed_high_lob",
                "scoreEligible": False,
                "confirmed": False,
                "confidence": "review",
            }
