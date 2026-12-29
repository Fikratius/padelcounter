"""Provisional one-sided finishes use the original publication clock."""

import unittest
from dataclasses import replace

from .plai_phases import veto
from .plai_rig_exchange import Bearing, winner
from .test_plai_rig_exchange import tape


class OneSideTest(unittest.TestCase):
    def example(self, side):
        early = [Bearing(i / 30, side, 5, 8 + i, 3, 0.2, 1.2) for i in range(16)]
        tail = [
            Bearing(3 + i / 30, side, 10 + i, 20 - i, 5, 1, 2)
            for i in range(7)
        ]
        event = dict(
            t=tail[-1].t,
            start=0,
            evidence="one_sided_disappearance",
            side=winner(side),
            availableAt=tail[-1].t + 2.5,
        )
        return early, tail, event

    def test_quiet_and_publication_clock(self):
        for side in (-1, 1):
            early, tail, event = self.example(side)
            rows = early + tail
            self.assertIsNone(veto(tape(rows), event))
            for s in (side, -side):
                high = [Bearing(4 + i / 30, s, 10, 20 + i) for i in range(5)]
                self.assertEqual(veto(tape(rows + high), event), "one_sided_activity")
                self.assertIsNone(veto(tape(rows + high[:1]), event))
                late = [replace(p, t=p.t + 1.6) for p in high]
                self.assertIsNone(veto(tape(rows + late), event))
            self.assertEqual(veto(tape(rows, through=4), event), "one_sided_incomplete")

    def test_stereo_does_not_transfer_across_a_gap(self):
        early, tail, event = self.example(1)
        mono = [Bearing(p.t, p.side, p.az, p.pitch) for p in tail]
        self.assertEqual(veto(tape(early + mono), event), "one_sided_unresolved")
        low = [replace(p, pitch=-4 - i) for i, p in enumerate(mono)]
        self.assertIsNone(veto(tape(early + low), event))
        self.assertIsNone(veto(tape(early + mono), dict(event, confirmed=True)))
        self.assertIsNone(veto(tape(early + mono), dict(event, scoreEligible=True)))
        self.assertIsNone(veto(tape(early + mono), dict(event, evidence="partial_return")))
