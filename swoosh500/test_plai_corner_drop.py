"""Symmetry and conservative corner-flight tests."""

import unittest
from dataclasses import replace

from .plai_corner_drop import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


class CornerTests(unittest.TestCase):
    def setUp(self):
        self.start = [Bearing(i / 30, -1, 12 + i, 20 + i) for i in range(7)]
        self.drop = [
            Bearing(1 + i / 30, 1, 31 - 0.2 * i, 21 - 2 * i, 6.2, 3.7, 3.4 - 0.27 * i)
            for i in range(9)
        ]
        self.after = [Bearing(1.8 + i / 30, 1, 27, 3 + 0.3 * i) for i in range(5)]

    def test_late_low_reacquisition_uses_the_same_sector(self):
        for side in (1, -1):
            rows = [
                replace(p, side=side * p.side, az=side * p.az, lateral=side * p.lateral)
                for p in self.start + self.drop + self.after
            ]
            [call] = recover(tape(rows))
            self.assertEqual(call["side"], "far" if side > 0 else "near")
            self.assertFalse(call["confirmed"] or call["scoreEligible"])
            self.assertFalse(list(recover(tape(rows, through=2.9))))
            self.assertEqual(
                [call], list(recover(tape(rows + [Bearing(3.2, -side, 3, 35)])))
            )

    def test_floor_bounce_return_or_switch_prevents_a_long_ball(self):
        for other in [
            self.after + [Bearing(2, 1, 27, -6)],
            self.after + [Bearing(2, 1, 27, 13)],
            self.after + [Bearing(2, -1, 29, 2)],
            self.after + [Bearing(2, 1, -24, 1)],
            self.after[:2],
        ]:
            self.assertFalse(list(recover(tape(self.start + self.drop + other))))
        self.assertFalse(list(recover(tape(self.drop + self.after))))
        self.assertFalse(
            list(
                recover(
                    tape(
                        self.start
                        + [replace(p, depth=2) for p in self.drop]
                        + self.after
                    )
                )
            )
        )

    def test_long_gap_requires_stereo_motion_and_low_entry(self):
        for sign in (1, -1):
            drop = [
                replace(r, az=sign * r.az, side=sign, lateral=sign * r.lateral)
                for r in self.drop
            ]
            lead = [replace(r, side=-sign) for r in self.start]
            after = [
                Bearing(2.1 + i / 30, sign, sign * 29, 4 - 0.25 * i) for i in range(12)
            ]
            for i in range(3):
                after[9 + i] = replace(
                    after[9 + i],
                    depth=8 - i * 0.4,
                    height=1.2 - i * 0.1,
                    lateral=sign * 4,
                )
            (call,) = recover(tape(lead + drop + after))
            self.assertEqual(call["side"], "near" if sign > 0 else "far")
            self.assertEqual(call["evidence"], "late_corner_rebound")
            self.assertFalse(call["confirmed"] or call["scoreEligible"])
            for other in (
                [replace(p, t=p.t - 0.4) for p in after],
                [replace(p, depth=7) for p in after],
                after[:-1],
            ):
                (call,) = recover(tape(lead + drop + other))
                self.assertEqual(call["evidence"], "occluded_corner_descent")
