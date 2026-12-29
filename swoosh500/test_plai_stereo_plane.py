"""Synthetic metric flights on either half, with and without a live reply."""

import math
import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_stereo_plane import recover
from .test_plai_rig_exchange import tape


def flight(side, final, velocity):
    points = []
    for i in range(9):
        t = (i - 8) / 30
        x, y, z = (x0 + t * v for x0, v in zip(final, velocity, strict=True))
        z -= 4.905 * t * t
        y *= side
        points.append(
            Bearing(
                2 + t,
                side,
                math.degrees(math.atan2(y, x)),
                math.degrees(math.atan2(z - 0.76, math.hypot(x, y))),
                x,
                y,
                z,
            )
        )
    return points


def incoming(side):
    cross = [Bearing(1 + i / 30, -side, 8 + i, 15 + 4 * i) for i in range(7)]
    receive = [
        Bearing(1.3 + i / 30, side, 8, -2, 5 + i / 3, 0.7, 0.5) for i in range(5)
    ]
    return cross + receive


class StereoPlaneTests(unittest.TestCase):
    def test_lob_projects_to_the_rear_before_ground(self):
        for side in (1, -1):
            high = flight(side, (7, 0.5, 2.5), (14, 1, -3))
            rows = incoming(side)[:7] + high
            [event] = recover(tape(rows))
            self.assertEqual(event["side"], "far" if side > 0 else "near")
            self.assertEqual(event["evidence"], "stereo_long_lob")
            self.assertAlmostEqual(event["t"], 2 + 3 / 14)
            self.assertAlmostEqual(
                event["estimatedHeight"], 2.5 - 3 * 3 / 14 - 4.905 * (3 / 14) ** 2
            )
            self.assertFalse(event["scoreEligible"] or event["confirmed"])
            self.assertFalse(list(recover(tape(rows, through=3.6))))
            self.assertFalse(list(recover(tape(rows + [Bearing(2.6, side, 20, 20)]))))
            self.assertEqual(
                list(recover(tape(rows + [Bearing(4, -side, 20, 20)]))), [event]
            )

    def test_low_return_needs_stereo_reception_and_vetoes_crossback(self):
        for side in (1, -1):
            net = flight(side, (1.1, 0.1, 0.65), (-13, 1, -2))
            rows = incoming(side) + net
            loose = [Bearing(2.3 + i / 30, -side, 50 + i, -11 - i) for i in range(4)]
            [event] = recover(tape(rows + loose))
            self.assertEqual(event["side"], "near" if side > 0 else "far")
            self.assertEqual(event["evidence"], "stereo_low_net")
            self.assertAlmostEqual(event["t"], 2 + 1.1 / 13)
            self.assertLess(event["estimatedHeight"], 0.8)
            self.assertFalse(list(recover(tape(net))))
            self.assertFalse(list(recover(tape(rows + [Bearing(2.2, -side, 7, 0)]))))
            self.assertFalse(
                list(recover(tape(rows + [replace(p, depth=4) for p in loose])))
            )
            self.assertFalse(list(recover(tape(rows + [Bearing(2.5, side, 15, 19)]))))

    def test_sweep_needs_the_same_post_and_no_new_flight(self):
        for side in (1, -1):
            rows = incoming(side) + flight(side, (2, 0.9, 0.6), (-7, 6, -2.6))
            sweep = [
                Bearing(2.1 + i / 30, side, side * (40 + 5 * i), 3) for i in range(8)
            ]
            [event] = recover(tape(rows + sweep))
            self.assertEqual(event["evidence"], "stereo_low_sweep")
            self.assertEqual(event["t"], event["fitEnd"])
            self.assertFalse(list(recover(tape(rows))))
            self.assertFalse(
                list(recover(tape(rows + [replace(p, az=-p.az) for p in sweep])))
            )
            self.assertFalse(
                list(recover(tape(rows + sweep + [Bearing(3, -side, 13, 3)])))
            )

    def test_short_inconsistent_or_outside_flight_does_not_certify_lob(self):
        high = flight(1, (7, 0.5, 2.5), (14, 1, -3))
        for track in [
            high[-4:],
            flight(1, (7, 4.8, 2.5), (14, 3, -3)),
            [replace(p, height=p.height + (i % 2)) for i, p in enumerate(high)],
            [replace(p, lateral=math.nan) for p in high],
        ]:
            self.assertFalse(list(recover(tape(incoming(1)[:7] + track))))
