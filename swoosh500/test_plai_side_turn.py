"""Mirror a measured corner flight and vary which plane is reached first."""

import math
import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_side_turn import recover
from .test_plai_rig_exchange import tape


def corner(side=1, mirror=1, gap=0.065, distance=7.6, speed=2.2, fps=30):
    entry = [Bearing(0.6 + i / 30, side, 3, 14) for i in range(6)]
    send = [Bearing(2 + i / 30, -side, 5, 17) for i in range(10)]
    rows = []
    # Glass at 3.0, floor at 3.0 + gap. Constant horizontal speed, with
    # a normal restitution of 0.72 at the side wall and 0.58 at the ground.
    for i in range(-int(0.47 * fps), int(0.46 * fps) + 1):
        h = i / fps
        v = h - gap
        x = 4.9675 + min(6 * h, -4.32 * h)
        y = distance + speed * h
        z = 0.0325 + max(-8 * v, 4.64 * v) - 4.905 * v * v
        az = mirror * math.degrees(math.atan2(x, y))
        pitch = math.degrees(math.atan2(z - 0.76, math.hypot(x, y)))
        rows.append(Bearing(3 + h, side, az, pitch, y, mirror * x, z))
    return entry + send + rows


class SideTurnTest(unittest.TestCase):
    def test_glass_first_requires_exchange_and_measured_wait(self):
        for side in (-1, 1):
            for mirror in (-1, 1):
                for fps in (30, 50):
                    rows = corner(side, mirror, fps=fps)
                    (call,) = recover(tape(rows))
                    self.assertAlmostEqual(call["t"], 3, delta=0.02)
                    self.assertAlmostEqual(call["estimatedFloorAt"], 3.065, delta=0.02)
                    self.assertEqual(call["side"], "near" if side == -1 else "far")
                    self.assertFalse(call["confirmed"] or call["scoreEligible"])
                    self.assertFalse(list(recover(tape(rows, through=5.2))))
                    self.assertEqual(
                        [call], list(recover(tape(rows + [Bearing(6.1, -side, 3, 20)])))
                    )

    def test_reverse_order_or_simultaneous_turn_has_no_winner(self):
        for gap in (-0.08, -0.05, -0.025, 0, 0.012):
            for speed in (-1, 3):
                self.assertFalse(list(recover(tape(corner(gap=gap, speed=speed)))))

    def test_no_new_decision_for_serve_continuation_or_weak_geometry(self):
        rows = corner()
        for bad in (
            rows[6:],
            rows + [Bearing(4.4, -1, 10, -3)],
            rows + [Bearing(5, 1, 15, 16)],
            [replace(p, depth=math.nan) for p in rows],
            [r for r in rows if not 2.88 < r.t < 3.12],
            [replace(p, az=p.az + (-1) ** i * 2) for i, p in enumerate(rows)],
        ):
            self.assertFalse(list(recover(tape(bad))))
