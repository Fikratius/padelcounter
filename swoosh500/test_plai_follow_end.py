"""Synthetic quartet traces and release-clock checks, without scene labels."""

import unittest
from dataclasses import replace

from .plai_follow_end import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def arc(start, side, az, pitches):
    return [
        Bearing(start + i / 15, side, angle, p)
        for i, (angle, p) in enumerate(zip(az, pitches, strict=True))
    ]


def history(side):
    return [
        Bearing(1 + i / 15, side, i, 10 + i, 3 + i / 10, 0.5, 1.2) for i in range(10)
    ] + [Bearing(2 + i / 15, -side, 45 + 3 * i, 10 + 2 * i) for i in range(10)]


class FollowTests(unittest.TestCase):
    def test_steep_drop_requires_complete_gap_and_no_deep_arrival(self):
        prior = history(1)
        drop = arc(4, 1, [18, 19, 20, 21], [35, 27, 20, 12])
        rows = prior + drop
        (q,) = recover(tape(rows))
        self.assertEqual(q["side"], "far")
        self.assertEqual(q["evidence"], "steep_interruption")
        self.assertFalse(q["confirmed"] or q["scoreEligible"])
        self.assertGreaterEqual(q["availableAt"], drop[-1].t + 2.3 + 0.2 - 1e-6)
        self.assertFalse(recover(tape(rows, through=6.4)))
        self.assertFalse(recover(tape(rows + [Bearing(6.5, -1, 3, 14)])))
        self.assertEqual([q], recover(tape(rows + [Bearing(6.6, -1, 3, 14)])))
        self.assertFalse(recover(tape(rows[:-1] + [replace(rows[-1], depth=6)])))

    def test_retrieval_turn_needs_the_exchange_and_coherent_side(self):
        trail = arc(4, -1, range(26, 44, 2), [8, 7, 5, 3, 1, 2, 4, 6, 8])
        prior = history(1)
        (q,) = recover(tape(prior + trail))
        self.assertEqual((q["side"], q["t"]), ("far", trail[4].t))
        self.assertEqual(q["evidence"], "low_retrieval_turn")
        self.assertFalse(recover(tape(prior[10:] + trail)))
        self.assertFalse(recover(tape(prior + [replace(p, az=30) for p in trail])))
        self.assertFalse(recover(tape(prior + trail + [Bearing(5.8, 1, 40, 9)])))
        stationary = [Bearing(4.6 + i / 30, -1, 42, 8) for i in range(300)]
        self.assertFalse(recover(tape(prior + trail + stationary, through=18)))
        self.assertFalse(
            recover(tape([replace(p, depth=float("nan")) for p in prior] + trail))
        )

    def test_mirrored_edge_recoil_and_passing_shot(self):
        for side in (-1, 1):
            prior = history(side)
            turn = arc(
                2.8,
                side,
                [76, 72, 68, 64, 58, 56, 59, 61, 66],
                [23, 17, 11, 5, 0, -3, -2, 1, 2],
            )
            departure = arc(
                2.8,
                side,
                [76, 72, 68, 64, 59, 55, 70, 65, 60, 55, 50],
                [13, 8, 4, 1, -2, 1, 25, 23, 20, 17, 14],
            )
            (a,) = recover(tape(prior + turn))
            (b,) = recover(tape(prior + departure))
            self.assertEqual(a["evidence"], "post_recoil")
            self.assertEqual(b["evidence"], "wide_pass")
            self.assertNotEqual(a["side"], b["side"])
            self.assertEqual(a["side"], "near" if side == -1 else "far")
            self.assertFalse(
                recover(tape(prior + [replace(p, az=-p.az) for p in turn]))
            )

    def test_high_lift_rejects_connected_or_high_reply(self):
        rise = arc(4, 1, range(-10, -4), [29, 31, 34, 36, 39, 42])
        track = history(1) + [replace(p, depth=3 - i / 5) for i, p in enumerate(rise)]
        loose = arc(5, -1, [65, 63, 62, 60], [8, 6, 5, 3])
        (call,) = recover(tape(track + loose))
        self.assertEqual(call["evidence"], "interrupted_lift")
        self.assertEqual(call["side"], "near")
        self.assertFalse(recover(tape(track)))
        self.assertFalse(recover(tape(track + [replace(p, az=10) for p in loose])))
        self.assertFalse(recover(tape(track + [replace(p, pitch=24) for p in loose])))
        self.assertFalse(recover(tape(track + loose + [Bearing(6, -1, 20, 12)])))
