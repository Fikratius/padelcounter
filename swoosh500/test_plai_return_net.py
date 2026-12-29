"""Synthetic receptions and low returns with lost stereo overlap."""

import math
import unittest
from dataclasses import replace

from .plai_return_net import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape
from .test_plai_stereo_plane import flight
from .test_plai_wing import arc


def _rally(side, height=0.68):
    launch = arc(0.4, -side, (-3, 9), (10, 27), (4.2, 1.5), 6)
    reception = arc(1.05, side, (22, 19), (17, 1), (2.3, 5.7), 7)
    shot = flight(side, (0.68, 1.2, height), (-15, -3, -2.7))
    mono = [Bearing(p.t, p.side, p.az, p.pitch) for p in shot[-3:]]
    return launch + reception + shot[:-3] + mono


class ReturnNetTests(unittest.TestCase):
    def test_crossing_and_mirrored_reception(self):
        for side in (-1, 1):
            rows = _rally(side)
            (q,) = recover(tape(rows))
            dt = 0.68 / 15
            self.assertAlmostEqual(q["t"], 2 + dt)
            self.assertAlmostEqual(
                q["estimatedHeight"], 0.68 - 2.7 * dt - 4.905 * dt**2
            )
            self.assertAlmostEqual(q["availableAt"], 4.2)
            self.assertEqual(q["side"], "near" if side == 1 else "far")
            self.assertFalse(q["scoreEligible"] or q["confirmed"])

    def test_first_fault_loose_pass_and_identity_jump(self):
        rows = _rally(1)
        for bad in (
            rows[6:],
            rows[:6] + rows[-9:],
            [replace(p, side=1) for p in rows],
            [replace(p, depth=math.nan) for p in rows[:13]] + rows[13:],
            rows[:-2] + [replace(rows[-2], az=-60), rows[-1]],
            _rally(1, height=1.6),
        ):
            self.assertEqual(list(recover(tape(bad))), [])

    def test_detached_roll_reply_and_capture_cutoff(self):
        rows = _rally(-1)
        loose = [Bearing(2.7 + i / 30, -1, 40, -30) for i in range(3)]
        (q,) = recover(tape(rows + loose))
        self.assertEqual(list(recover(tape(rows, through=3.9))), [])
        self.assertEqual(list(recover(tape(rows + [Bearing(4.1, 1, 3, 15)]))), [q])
        for reply in (
            [Bearing(2.8, 1, 8, -3)],
            [Bearing(3.2, -1, 1, 15)],
            loose + [Bearing(3.0, -1, 10, -5), Bearing(3.1, -1, 7, -8)],
        ):
            self.assertEqual(list(recover(tape(rows + reply))), [])
