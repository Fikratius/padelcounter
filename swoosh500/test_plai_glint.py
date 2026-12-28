"""Matched and mismatched near/far tracks, with no source labels."""

import unittest
from dataclasses import replace

from .plai_glint import relink
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


class GlintTest(unittest.TestCase):
    def setUp(self):
        self.approach = [Bearing(i / 30, 1, 8, 15) for i in range(9)] + [
            Bearing(2 + i / 30, -1, 10, 31 - 2 * i, depth=2 + i / 3, height=2 - i / 10)
            for i in range(12)
        ]
        self.low = [Bearing(3, -1, 10, -4, depth=8, height=0.2)]
        self.returned = [
            Bearing(4 + i / 30, -1, 9, -3, depth=8, height=0.4) for i in range(3)
        ]
        self.fixed = [
            Bearing(2.6 + i / 30, 1, 45 + i % 2, 19) for i in range(24) if i != 12
        ]

    def test_fixed_opposite_cannot_erase_depth_supported_drop(self):
        rows = self.approach + self.fixed + self.low + self.returned
        [event] = relink(tape(rows))
        self.assertEqual(event["side"], "far")
        self.assertFalse(event["confirmed"] or event["scoreEligible"])
        self.assertAlmostEqual(event["availableAt"], 4.7)
        [rev] = relink(tape([replace(p, side=-p.side, az=-p.az) for p in rows]))
        self.assertEqual(rev["side"], "near")
        self.assertFalse(list(relink(tape(rows, through=4.4))))
        self.assertEqual(list(relink(tape(rows + [Bearing(5, 1, 10, 18)]))), [event])

    def test_visible_reply_or_lack_of_stereo_prevents_proposal(self):
        for altered in (
            [replace(p, depth=6.0) for p in self.fixed],
            [replace(p, pitch=i * 2) for i, p in enumerate(self.fixed)],
            self.fixed[:7],
            [*self.fixed, Bearing(4.25, -1, 20, 27)],
        ):
            self.assertFalse(
                list(relink(tape(self.approach + altered + self.low + self.returned)))
            )
        for missing in (self.approach, self.returned, self.low):
            rows = self.fixed + [
                p
                for part in (self.approach, self.low, self.returned)
                if part is not missing
                for p in part
            ]
            self.assertFalse(list(relink(tape(rows))))

    def test_fixed_inliers_must_straddle_drop_without_new_flight(self):
        before = [Bearing(2.4 + i / 30, 1, 45, 19) for i in range(18)]
        flight = [Bearing(3.8 + i / 30, 1, 10 + 3 * i, 26) for i in range(5)]
        rows = self.approach + self.low + self.returned
        # One outlier after the drop cannot extend the stationary track.
        self.assertFalse(list(relink(tape(rows + before + flight[:1]))))
        # A sustained reply cannot be discarded as a minority of outliers.
        self.assertFalse(list(relink(tape(rows + self.fixed + flight))))
