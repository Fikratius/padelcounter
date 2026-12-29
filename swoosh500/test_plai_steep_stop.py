"""A prior low ray need not be a trajectory's final drop."""

import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_rig_flight import decide, hypothesis
from .test_plai_rig_exchange import tape


class SteepStopTests(unittest.TestCase):
    def setUp(self):
        self.cross = [Bearing(i / 30, 1, 20 + 4 * i, 12 + i) for i in range(8)]
        self.low = [
            Bearing(0.6 + i / 30, -1, -58 + i / 2, pitch)
            for i, pitch in enumerate(
                (-4, -7, -10, -14, -12, -9, -6, -4, -2, -1, -1, -2, -3, -4)
            )
        ]

    def test_flat_return_cannot_reuse_the_old_dip(self):
        for half in (-1, 1):
            for sign in (-1, 1):
                rows = [
                    replace(p, side=p.side * half, az=p.az * sign)
                    for p in self.cross + self.low
                ]
                self.assertIsNone(hypothesis(rows))
                self.assertEqual(decide(tape(rows)), [])

    def test_deeper_finish_stereo_and_high_flight_remain_candidates(self):
        drop = [replace(p, pitch=-i - 1) for i, p in enumerate(self.low)]
        stereo = [replace(p, depth=2) for p in self.low]
        high = [replace(self.low[0], pitch=12), *self.low[1:]]
        for tail in (drop, stereo, high):
            rows = self.cross + tail
            self.assertEqual(hypothesis(rows), (-1, "steep_stop", 1.75))
            [event] = decide(tape(rows))
            self.assertEqual(event["evidence"], "steep_stop")
            self.assertGreaterEqual(event["availableAt"], tail[-1].t + 1.75)
            self.assertFalse(event["confirmed"] or event["scoreEligible"])
