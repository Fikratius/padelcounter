"""A high ball reappears low in the same deep corner after an occlusion.

The order of wall and floor is uncertain. Only propose a provisional long
ball when no low bounce or continued return contradicts it.
"""

from itertools import pairwise
from math import isfinite, radians, tan

from .plai_phases import bursts
from .plai_rig_exchange import winner


def _corner(points):
    # Bearings should remain in the same sector. A rising return, a
    # significant bounce or a pickup sweeping across the court is a veto.
    if max(p.az for p in points) - min(p.az for p in points) > 12:
        return False
    if sum(p.depth > 5 and abs(p.lateral) > 3 for p in points) < 2:
        return False
    low = points[0].pitch
    for p in points:
        low = min(low, p.pitch)
        if low < -3 or p.pitch - low > 4:
            return False
    return True


def _late_rebound(descent, after):
    """A falling ball still airborne too late for uninterrupted descent.

    Approximate the largest height compatible with the last angle using
    the full half-court diagonal plus mount allowance. Allow 2.5 m/s of
    residual upward motion for perspective. A violation suggests a missed
    rebound, never a directly measured order of glass and floor contacts.
    """
    last = descent[-1]
    if last.pitch >= 45 or any(b.pitch > a.pitch for a, b in pairwise(descent)):
        return False
    located = [p for p in after if isfinite(p.height) and p.depth > 5]
    if len(located) < 3:
        return False
    a, b = located[0], located[-1]
    if a.depth - b.depth < 0.4 or a.height - b.height < 0.1:
        return False
    ceiling = 0.77 + 12 * tan(radians(last.pitch))
    dt = a.t - last.t
    return ceiling + 2.5 * dt - 4.905 * dt * dt < -0.3


def recover(tape):
    for group in bursts(tape.rows):
        top = max(group, key=lambda p: p.pitch)
        last = group[-1]
        if abs(last.az) < 20 or last.pitch < 0 or top.pitch < 15:
            continue
        descent = group[group.index(top) :]
        if len(descent) < 6 or top.pitch - last.pitch < 10:
            continue
        t = last.t
        ready = tape.release(t + 1.7)
        if ready is None:
            continue
        after = tape.through(t, t + 1.7)[1:]
        if len(after) < 3 or after[0].t - t > 1:
            continue
        if any(b.t - a.t > 0.2 for a, b in pairwise(descent)) or any(
            b.t - a.t > 0.2 for a, b in pairwise(after)
        ):
            continue
        if any(p.side != last.side for p in after) or not _corner(descent + after):
            continue
        prior = tape.through(t - 4, top.t)[:-1]
        if sum(p.side != last.side for p in prior) < 5:
            continue
        rebound = _late_rebound(descent, after)
        yield {
            "t": t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(last.side if rebound else -last.side),
            "evidence": "late_corner_rebound" if rebound else "occluded_corner_descent",
            "confirmed": False,
            "scoreEligible": False,
            "confidence": "review",
        }
