"""Associate measured rays at a conflict without interpolating a single frame."""

from collections import deque
from copy import copy
from heapq import merge
from itertools import pairwise
from math import dist, hypot, isfinite
from statistics import median

from .plai_rig_exchange import bearing


def follows(history, point):
    """A local angular extrapolation with an independent stereo speed veto."""
    if len(history) < 3:
        return False
    anchor = history[-1]
    dt = point.t - anchor.t
    recent = [p for p in history if anchor.t - p.t <= 0.16]
    if len(recent) < 3 or not 0 < dt <= 0.3:
        return False
    if any(b.t - a.t > 0.09 for a, b in pairwise(recent)):
        return False

    # A single stray observation shouldn't set the velocity. The median
    # of all short secants works at either supported camera frame rate.
    def speed(attr):
        return median(
            (getattr(b, attr) - getattr(a, attr)) / (b.t - a.t)
            for i, a in enumerate(recent)
            for b in recent[i + 1 :]
        )

    va, vp = speed("az"), speed("pitch")
    if not 12 <= hypot(va, vp) <= 450:
        return False
    if dt > 0.12 and not any(isfinite(p.depth) for p in recent):
        return False
    for q in [*recent, point]:
        delta = q.t - anchor.t
        error = hypot(
            q.az - anchor.az - va * delta, q.pitch - anchor.pitch - vp * delta
        )
        if error > 2 + 15 * abs(delta):
            return False
    if isfinite(point.depth):
        last = next((p for p in reversed(recent) if isfinite(p.depth)), None)
        if last:
            step = dist(
                (point.depth, point.lateral, point.height),
                (last.depth, last.lateral, last.height),
            )
            if step > 0.7 + 45 * (point.t - last.t):
                return False
    return True


class Identity:
    """Keep a short motion history for each half, with a clean anchor expiry."""

    def __init__(self):
        self.history = {s: deque(maxlen=10) for s in (-1, 1)}
        self.clean = {}
        self.links = []
        self.stats = {"conflicts": 0, "linked": 0, "stereo": 0, "ambiguous": 0}

    def observe(self, t, rays, clean):
        if clean is not None:
            self.clean[clean.side] = t
            self.history[clean.side].append(clean)
            return clean
        if not rays:
            return None
        self.stats["conflicts"] += 1
        choices = []
        for side, history in self.history.items():
            if side not in self.clean or t - self.clean[side] > 0.6:
                continue
            group = [r for r in rays if r["side"] == side]
            if not group:
                continue
            # Never fuse inconsistent rays. If the pair disagrees, only
            # accept one actual observation, and only on a unique match.
            pair = bearing(t, group)
            options = [pair] if pair else [bearing(t, [r]) for r in group]
            choices.extend(p for p in options if p and follows(history, p))
        if len(choices) != 1:
            self.stats["ambiguous"] += int(len(choices) > 1)
            return None
        p = choices[0]
        self.history[p.side].append(p)
        self.links.append(p)
        self.stats["linked"] += 1
        self.stats["stereo"] += int(isfinite(p.depth))
        return p

    def augment(self, tape):
        """Keep the original trace for the baseline and its phase guards."""
        if not self.links:
            return tape
        extended = copy(tape)
        extended.rows = list(merge(tape.rows, self.links, key=lambda q: q.t))
        extended.stamps = [q.t for q in extended.rows]
        return extended
