"""Decline an unanchored low arc if a separate moving object competes.

Two co-height lenses cannot see a single point simultaneously above and
below their horizon. Keep the conflicting observations even when the usual
stereo history clears. This only vetoes a new estimate, never a source ray.
"""

from collections import deque
from math import dist, expm1, hypot


class GravityConflict:
    def __init__(self):
        self.pairs = deque()

    def observe(self, t, rays):
        """Called once per validated exposure, before clearing the fit history."""
        while self.pairs and t - self.pairs[0][0] > 0.65:
            self.pairs.popleft()
        if len(rays) != 2:
            return
        low, high = sorted(rays, key=lambda r: r["direction"][2])
        if (
            low["side"] == high["side"]
            and low["camera"] != high["camera"]
            and abs(low["origin"][2] - high["origin"][2]) < 0.001
            and low["direction"][2] < -max(0.025, 4 * low["angularSigma"])
            and high["direction"][2] > max(0.025, 4 * high["angularSigma"])
            and dist(low["direction"], high["direction"]) > 0.19
        ):
            self.pairs.append((t, low, high))

    def ambiguous(self, estimate, drag, gravity):
        if estimate["method"] != "gravity_only" or len(self.pairs) < 3:
            return False
        side = estimate["side"]
        xyz = (side * estimate["depth"], estimate["lateral"], estimate["height"])
        run = []
        for t, low, high in self.pairs:
            dt = t - estimate["t"]
            if dt >= 0 or low["side"] != side:
                continue
            travel = -expm1(-drag * dt) / drag
            d = [
                a + b * travel - o
                for a, b, o in zip(xyz, estimate["velocity"], low["origin"])
            ]
            d[2] -= gravity * (dt - travel) / drag
            r = hypot(*d)
            # The past lower ray must independently agree with the new fit.
            if (
                r < 1
                or d[2] + low["origin"][2] < 0.03
                or dist([v / r for v in d], low["direction"]) > 4 * low["angularSigma"]
            ):
                run.clear()
                continue
            if run and (t - run[-1][0] > 0.05 or high["camera"] != run[-1][1]):
                run.clear()
            run.append((t, high["camera"], high["direction"]))
            if len(run) < 3:
                continue
            # Require coherent movement of the conflicting upper track.
            a, b, c = [s[2] for s in run[-3:]]
            ab, bc = dist(a, b), dist(b, c)
            if (
                min(ab, bc) > 0.012
                and max(ab, bc) < 0.16
                and 0.5 < ab / bc < 2
                and dist(a, c) > max(0.05, 0.95 * (ab + bc))
            ):
                return True
        return False
