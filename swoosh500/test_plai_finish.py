"""Synthetic quartet geometry, mirrored court checks and partial buffers."""

import unittest
from dataclasses import replace

from .plai_finish import high_exit, short_finish, stranded, wide_cross
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def history():
    return [
        Bearing(i / 30, -1 if i < 24 else 1, 12, 9 if i < 18 else 31) for i in range(48)
    ]


class FinishTests(unittest.TestCase):
    def check(self, proposals, rows, expected):
        [q] = proposals(tape(rows))
        self.assertEqual(q["side"], expected)
        self.assertEqual(q["confidence"], "review")
        self.assertFalse(q["scoreEligible"] or q["confirmed"])
        self.assertLess(q["t"], q["availableAt"])
        self.assertFalse(list(proposals(tape(rows, through=q["availableAt"] - 0.3))))
        later = rows + [Bearing(q["availableAt"] + 0.1, 1, 12, 40)]
        self.assertEqual([q], list(proposals(tape(later))))
        flip = [replace(p, side=-p.side, az=-p.az) for p in rows]
        [opposite] = proposals(tape(flip))
        self.assertNotEqual(q["side"], opposite["side"])

    def test_roll_after_sustained_crossing(self):
        roll = [Bearing(i / 30, -1, 10, 1 if i < 82 else -6) for i in range(53, 146)]
        rows = history() + roll
        self.check(stranded, rows, "far")
        self.assertFalse(list(stranded(tape(roll))))
        late = [Bearing(i / 30, -1, 10, -6 if i == 152 else 0) for i in range(53, 153)]
        self.assertFalse(list(stranded(tape(history() + late))))
        for side in (-1, 1):
            reply = rows + [Bearing(5, side, 10, 18)]
            self.assertFalse(list(stranded(tape(reply))))

    def test_high_departure_needs_stereo_and_quiet(self):
        flight = [
            Bearing(
                1.8 + i / 30,
                -1,
                10,
                36 - 2 * i,
                depth=3 + 0.36 * i,
                height=2.9 - 0.08 * i,
            )
            for i in range(11)
        ]
        rows = history() + flight
        self.check(high_exit, rows, "near")
        for edited in (
            [replace(p, height=0.1) for p in flight],
            [replace(p, depth=float("nan")) for p in flight],
            [replace(p, height=float("nan")) for p in flight],
            [replace(p, depth=7 - p.depth) for p in flight],
            flight + [Bearing(3, 1, 12, 22)],
        ):
            self.assertFalse(list(high_exit(tape(history() + edited))))

    def test_around_post_excludes_wrong_post_and_rolls(self):
        prior = history()
        prior[-1] = replace(prior[-1], az=71)
        arrival = [Bearing(1.8 + i / 30, -1, 67 - 6 * i, 16 - i) for i in range(5)]
        self.check(wide_cross, prior + arrival, "far")
        for edited in (
            [replace(p, az=-p.az) for p in arrival],
            [*arrival[:2], replace(arrival[2], az=-45), *arrival[3:]],
            [replace(p, pitch=-3) for p in arrival],
            [replace(p, t=p.t + 0.5) for p in arrival],
            arrival + [Bearing(3, 1, 10, 18)],
        ):
            self.assertFalse(list(wide_cross(tape(prior + edited))))

    def test_deep_lob_needs_a_receding_stereo_track(self):
        launch = history()[:20]
        lob = [
            Bearing(
                1 + i / 30, 1, 12, 32 - 3 * i, depth=3 + 0.4 * i, height=3 - 0.15 * i
            )
            for i in range(8)
        ]
        self.check(short_finish, launch + lob, "far")
        for edited in (
            [replace(p, depth=9 - p.depth) for p in lob],
            [replace(p, height=float("nan")) for p in lob],
            lob + [Bearing(1.9, -1, 10, 15)],
            lob + [Bearing(2.5, 1, 10, 28)],
        ):
            self.assertFalse(list(short_finish(tape(launch + edited))))

    def test_return_falls_below_tape(self):
        prior = history()[:22]
        stop = [
            Bearing(
                1 + i / 30, 1, 10, 7 - i / 2, depth=4 - 0.28 * i, height=1.3 - 0.05 * i
            )
            for i in range(12)
        ]
        self.check(short_finish, prior + stop, "near")
        self.assertFalse(list(short_finish(tape(stop))))
        self.assertFalse(
            list(short_finish(tape(prior + stop + [Bearing(2, -1, 20, 14)])))
        )
        plunge = [replace(p, pitch=32 - 4 * i) for i, p in enumerate(stop)]
        self.check(short_finish, prior + plunge, "near")
        self.assertFalse(
            list(short_finish(tape(prior + [replace(p, depth=6) for p in plunge])))
        )
