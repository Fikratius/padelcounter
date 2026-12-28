"""Depth and elevation traces without hidden scenes or reference labels."""

import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_wall_return import wall_return
from .test_plai_rig_exchange import tape


class WallReturnTests(unittest.TestCase):
    def setUp(self):
        self.lob = [Bearing(i / 30, -1, 10, 18 + 2 * i) for i in range(10)]
        self.flight = [
            Bearing(2 + i / 30, 1, 8, 12 - i, depth=8.5 - i / 3, height=2.4 - i / 6)
            for i in range(12)
        ]
        self.roll = [Bearing(3 + i / 30, -1, 12, -6) for i in range(20)]

    def test_low_roll_cannot_resurrect_a_supported_high_rebound(self):
        rows = self.lob + self.flight + self.roll
        [e] = wall_return(tape(rows))
        self.assertEqual(e["side"], "far")
        self.assertFalse(e["confirmed"] or e["scoreEligible"])
        self.assertAlmostEqual(e["availableAt"], 4.7)
        [mirror] = wall_return(tape([replace(p, side=-p.side) for p in rows]))
        self.assertEqual(mirror["side"], "near")
        self.assertFalse(list(wall_return(tape(rows, through=4.4))))
        self.assertEqual(list(wall_return(tape(rows + [Bearing(5, 1, 20, 20)]))), [e])

    def test_prior_floor_continued_play_or_missing_depth_veto(self):
        rows = self.lob + self.flight + self.roll
        for altered in (
            rows + [Bearing(1.5, 1, 25, -3)],
            rows + [Bearing(2.45 + i / 30, -1, 10, 25) for i in range(6)],
            rows + [Bearing(4, -1, 15, 23)],
            self.flight + self.roll,
            self.lob + self.flight,
            [replace(q, depth=float("nan")) for q in rows],
            [replace(q, height=1) for q in rows],
            self.lob
            + [replace(q, depth=5 + i / 3) for i, q in enumerate(self.flight)]
            + self.roll,
        ):
            self.assertFalse(list(wall_return(tape(altered))))
