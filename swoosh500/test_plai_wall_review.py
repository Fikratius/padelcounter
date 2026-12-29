"""Analytic flights in both directions with a gap at the net."""

import math
import unittest

from .plai_rig_exchange import bearing, winner
from .plai_wall_review import review


def shot(side, lateral, height=2.6, fps=30):
    rays = {}
    for i in range(-fps // 3, round(fps * (0.52 if lateral else 0.68))):
        dt = i / fps
        if abs(dt) < 0.13:
            continue
        t = 1 + dt
        offset = -math.expm1(-0.22 * dt) / 0.22
        y = (12 if lateral else 15) * offset
        x = 2 + 5.8 * offset if lateral else 0.6
        z = height + 1.2 * offset - 9.81 * (dt - offset) / 0.22
        s = side if y > 0 else -side
        rays[t] = []
        for lens in (0, 1):
            origin = (0.015 if s < 0 else 0.075, 0.06 if lens else -0.06, 0.76)
            d = (side * y - origin[0], x - origin[1], z - origin[2])
            rays[t].append(
                {
                    "direction": [a / math.hypot(*d) for a in d],
                    "origin": origin,
                    "side": s,
                    "camera": f"{s}:{lens}",
                    "observationId": f"{i}/{lens}",
                }
            )
    rows = [bearing(t, r) for t, r in rays.items()]
    q = {
        "evidence": "lost_flight",
        "side": winner(side),
        "t": rows[-1].t,
        "availableAt": rows[-1].t + 1.9,
    }
    return rows, rays, q


class WallTest(unittest.TestCase):
    def test_direct_fault_and_mirror(self):
        for side in (-1, 1):
            for lateral in (True, False):
                for fps in (30, 50):
                    rows, rays, q = shot(side, lateral, fps=fps)
                    a = review(rows, rays, q)
                    self.assertEqual(a["side"], winner(-side))
                    part = "side" if lateral else "glass"
                    self.assertEqual(a["evidence"], f"projected_{part}_before_floor")
                    self.assertEqual(a["availableAt"], q["availableAt"])
                    self.assertGreaterEqual(a["wallFitCount"], 9)

    def test_floor_first_and_uncorroborated_track(self):
        for side in (-1, 1):
            rows, rays, q = shot(side, False, height=1.15)
            self.assertIs(review(rows, rays, q), q)
            rows, rays, q = shot(side, True)
            self.assertIs(review([p for p in rows if p.side == side], rays, q), q)
            for extra in (
                {"evidence": "angular_double_bounce"},
                {"confirmed": True},
                {"availableAt": q["t"] + 0.02},
            ):
                original = {**q, **extra}
                self.assertIs(review(rows, rays, original), original)
