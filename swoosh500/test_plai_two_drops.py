"""Synthetic occluded drops and separated ball-handling sequences."""

import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_two_drops import recover
from .test_plai_rig_exchange import tape


def example(side):
    prior = [Bearing(i / 30, -side, 0, 8 + i) for i in range(9)]
    descent = [
        Bearing(1 + i / 30, side, i, 13 - 2 * i, depth=3 + i / 2, height=1.6 - i * 0.15)
        for i in range(10)
    ]
    floor = [
        Bearing(
            2 + i / 30,
            side,
            18,
            abs(i - 7) - 6,
            depth=7,
            height=0.08 + abs(i - 7) * 0.1,
        )
        for i in range(15)
    ]
    return prior + descent + floor


class TwoDropsTests(unittest.TestCase):
    def test_angular_turn_does_not_follow_a_detached_pickup(self):
        for side in (-1, 1):
            rows = example(side)
            [call] = recover(tape(rows))
            self.assertEqual(call["side"], "near" if side == 1 else "far")
            self.assertAlmostEqual(call["t"], 2 + 7 / 30)
            self.assertFalse(call["scoreEligible"] or call["confirmed"])
            later = [Bearing(3.2, side, -35, 1), Bearing(5, -side, 30, 22)]
            self.assertEqual([call], list(recover(tape(rows + later))))
            self.assertFalse(list(recover(tape(rows, through=4))))

    def test_prior_exchange_scale_and_same_half_required(self):
        rows = example(1)
        for invalid in (
            rows[9:],
            [replace(p, depth=float("nan")) if p.t >= 2 else p for p in rows],
            [replace(p, side=-1) if p.t >= 2 else p for p in rows],
            [replace(p, az=-60) if p.t >= 2 else p for p in rows],
        ):
            self.assertFalse(list(recover(tape(invalid))))

    def test_possible_continuation_vetoes_early_drop(self):
        for later in (
            Bearing(3.2, 1, -35, 22),
            Bearing(3.2, -1, -35, 1),
            Bearing(3.2, 1, 19, 1),
        ):
            self.assertFalse(list(recover(tape(example(1) + [later]))))
