"""Reception checks on synthetic bearings, independent of match files."""

import unittest
from dataclasses import replace

from .test_plai_rig_exchange import tape
from .test_plai_phases import flight
from .plai_reception import airborne_loss, elevated, reception


class ReceptionTests(unittest.TestCase):
    def test_only_use_already_released_two_sided_airborne_motion(self):
        front = flight(0.3, 10, 1, 14, 2)
        loose = flight(1, 10, -1, 4, 1)
        late = flight(2, 9, -1, 18, 21)
        sensor = tape(front + loose + late)
        self.assertFalse(elevated(sensor, 1.8))
        self.assertFalse(elevated(sensor, 2.15))
        self.assertTrue(elevated(sensor, 2.5))
        self.assertFalse(elevated(sensor, 5))

    def test_lost_airborne_flight_is_ambiguous(self):
        e = dict(t=2, evidence="lost_flight")
        self.assertTrue(airborne_loss(tape(flight(1.6, 12, 1, 37, 16)), e))
        self.assertFalse(airborne_loss(tape(flight(1.6, 12, 1, 37, 3)), e))
        self.assertFalse(airborne_loss(tape(flight(1.6, 12, 1, 16, 37)), e))
        self.assertFalse(airborne_loss(tape([]), e))

    def test_sparse_reception_requires_return_and_quiet(self):
        first = flight(0.2, 14, -1, 2, 23)
        lob = flight(1, 10, 1, 12, 37)
        for tail, kind in [
            (flight(1.65, 9, -1, 38, 19), "interrupted_lob"),
            (flight(1.65, 9, -1, 4, -4), "low_after_overhead"),
            (
                [
                    replace(p, depth=4 + i * 0.4)
                    for i, p in enumerate(flight(1.65, 10, -1, 24, 2))
                ],
                "deep_reception",
            ),
        ]:
            scene = first + lob + tail
            [q] = list(reception(tape(scene)))
            self.assertEqual(q["evidence"], kind)
            self.assertFalse(q["scoreEligible"])
            self.assertGreaterEqual(q["availableAt"], tail[-1].t + 2.2)
            self.assertEqual(list(reception(tape(scene, through=3))), [])
            self.assertEqual(list(reception(tape(tail))), [])
            self.assertFalse(
                any(p["t"] == q["t"] for p in reception(tape(scene + flight(3, 8, 1))))
            )
            reversed_scene = [replace(p, side=-p.side) for p in scene]
            [opposite] = list(reception(tape(reversed_scene)))
            self.assertNotEqual(q["side"], opposite["side"])
