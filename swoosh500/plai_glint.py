"""Relink a deep fall across an implausibly stationary opposite-side track."""

from math import hypot, isfinite
from statistics import median

from .plai_rig_exchange import winner


def hovering(points, at):
    """Sustained, almost fixed angular position is weak evidence of flight."""
    if len(points) < 8 or any(isfinite(p.depth) for p in points):
        return False
    az = median(p.az for p in points)
    pitch = median(p.pitch for p in points)
    if pitch < 10:
        return False
    stable = [p for p in points if hypot(p.az - az, p.pitch - pitch) <= 5]
    # Do not treat a short new flight as noise in a long stable track.
    # Only the stationary inliers can establish continuity across the drop.
    return (
        len(stable) >= 0.8 * len(points)
        and len(points) - len(stable) <= 2
        and stable[0].t < at < stable[-1].t
        and stable[-1].t - stable[0].t >= 0.5
    )


def relink(tape):
    """Demand depth-supported descent, a low reacquisition and no return.

    The alternate track must straddle the low observation. A stationary
    player or a glint alone cannot earn a point. Never synthesize a bounce.
    """
    for p in tape.rows:
        if not (p.depth >= 5 and p.height <= 0.6):
            continue
        ready = tape.release(p.t + 1.5)
        if ready is None:
            continue
        interval = tape.through(p.t - 1.5, p.t + 1.5)
        other = [q for q in interval if q.side != p.side]
        if not hovering(other, p.t):
            continue
        same = [q for q in interval if q.side == p.side]
        before = [q for q in same if q.t < p.t and q.depth > 0]
        if len(before) < 4 or p.t - before[-1].t > 1:
            continue
        if not (p.depth - before[0].depth > 2 and before[0].height > 1.5):
            continue
        after = [q for q in same if q.t > p.t]
        if any(q.pitch > 5 for q in after):
            continue
        if sum(q.depth >= 5 and q.height < 0.8 for q in after) < 2:
            continue
        prior = tape.through(p.t - 6, before[0].t)
        if sum(q.side != p.side for q in prior) < 5:
            continue
        yield {
            "t": p.t,
            "start": prior[0].t,
            "availableAt": ready,
            "side": winner(p.side),
            "evidence": "deep_drop_past_fixed_ray",
            "scoreEligible": False,
            "confirmed": False,
            "confidence": "review",
        }
