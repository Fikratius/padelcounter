"""Synthetic net bearings. No match data or reference input."""

import math
import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing, winner
from .plai_wall_seam import reconsider
from .test_plai_rig_exchange import tape


def flight(side, sign, fps, *, reflect=True):
    def sample(dt):
        u = -math.expm1(-0.22 * dt) / 0.22
        x = 3.2 + 4.4 * u if reflect else 2.5 + 3 * u
        if reflect and x > 4.97:
            x = 4.97 - 0.8 * (x - 4.97)
        y = 8 * u
        h = 2.68 + 0.8 * u - 9.81 * (dt - u) / 0.22
        az = sign * math.degrees(math.atan2(x, abs(y)))
        pitch = math.degrees(math.atan2(h - 0.76, math.hypot(x, y)))
        return Bearing(1 + dt, side if dt > 0 else -side, az, pitch)

    # Occluded through the side impact. Only angular samples are provided.
    launch = [sample(-0.1 + i / fps) for i in range(-round(fps * 0.3), 1)]
    tail = [sample(0.55 + i / fps) for i in range(round(fps * 0.2) + 1)]
    rows = [*launch, sample(0.1), *tail]
    event = dict(
        evidence="lost_flight",
        side=winner(side),
        start=0.0,
        t=tail[-1].t,
        availableAt=tail[-1].t + 1.9,
    )
    return rows, event


class InterruptedWideTests(unittest.TestCase):
    def test_mirrored_deflection_preserves_deadline(self):
        for side in (-1, 1):
            for sign in (-1, 1):
                for fps in (30, 50):
                    rows, event = flight(side, sign, fps)
                    q = reconsider(tape(rows), event)
                    self.assertEqual(q["evidence"], "interrupted_wide_cross")
                    self.assertEqual(q["side"], winner(-side))
                    self.assertEqual(q["t"], event["t"])
                    self.assertEqual(q["availableAt"], event["availableAt"])
                    self.assertFalse(q["confirmed"] or q["scoreEligible"])
                    self.assertNotIn("wallAt", q)
                    late = Bearing(3.6, -side, 0, 10)
                    self.assertEqual(q, reconsider(tape(rows + [late]), event))

    def test_unbroken_path_or_insufficient_support(self):
        rows, event = flight(1, 1, 30, reflect=False)
        self.assertIs(reconsider(tape(rows), event), event)
        rows, event = flight(1, 1, 30)
        for invalid in (
            rows[-11:],
            rows[:-7] + [replace(p, pitch=-1 + i / 4) for i, p in enumerate(rows[-7:])],
            rows + [Bearing(2.2, -1, 5, 5)],
            rows[:-1] + [replace(rows[-1], pitch=-6)],
            rows[:-1] + [replace(rows[-1], az=-50)],
            rows[:-8] + [replace(rows[-8], pitch=-4)] + rows[-7:],
        ):
            self.assertIs(reconsider(tape(invalid), event), event)
        self.assertIs(reconsider(tape(rows, through=2.0), event), event)
        for change in (
            {"confirmed": True},
            {"scoreEligible": True},
            {"serve": True},
            {"weakServe": True},
            {"availableAt": 2.4},
            {"start": 1.0},
            {"evidence": "projected_side_before_floor"},
        ):
            original = {**event, **change}
            self.assertIs(reconsider(tape(rows), original), original)
