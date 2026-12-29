"""A clipped overhead needs an active exchange and a complete decision clock."""

from dataclasses import replace
from unittest import TestCase

from .plai_rig_exchange import Bearing
from .plai_short_overhead import recover
from .test_plai_rig_exchange import tape


class OverheadTests(TestCase):
    def setUp(self):
        self.drive = [Bearing(i / 30, 1, i, 4 + 3 * i, 6 - i * 0.5) for i in range(11)]
        self.low = [Bearing(0.5 + i / 30, -1, 40 - i, 14 - i * 2) for i in range(8)]
        self.high = [Bearing(2 + i / 30, 1, 15, 32 - 4 * i) for i in range(4)]

    def test_requires_both_prior_flights_and_an_uninterrupted_wait(self):
        for side in (-1, 1):
            rows = [
                replace(p, side=p.side * side, az=-p.az)
                for p in self.drive + self.low + self.high
            ]
            [q] = recover(tape(rows))
            self.assertEqual(q["side"], "near" if side == 1 else "far")
            self.assertGreaterEqual(q["availableAt"], rows[-1].t + 2)
            self.assertFalse(q["confirmed"] or q["scoreEligible"])
            self.assertFalse(list(recover(tape(rows, through=4))))
            self.assertFalse(list(recover(tape(rows + [Bearing(3, side, 6, 18)]))))
            self.assertEqual([q], list(recover(tape(rows + [Bearing(5, side, 6, 18)]))))

    def test_an_isolated_glint_or_unsupported_lift_is_insufficient(self):
        for rows in (
            self.low + self.high,
            self.drive + self.high,
            self.drive + self.low + self.high[:1],
            self.drive + self.low + [replace(p, pitch=32) for p in self.high],
            [replace(p, depth=5) for p in self.drive] + self.low + self.high,
        ):
            self.assertFalse(list(recover(tape(rows))))
