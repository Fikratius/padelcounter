"""Synthetic bilateral exchanges, with release clocks and no review inputs."""

import math
import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_wing import recover
from .test_plai_rig_exchange import tape


def arc(t, side, az, pitch, depth, n=8):
    def point(i):
        def lerp(bounds):
            return bounds[0] + (bounds[1] - bounds[0]) * i / (n - 1)

        a, p, d = map(lerp, (az, pitch, depth))
        x = d * math.tan(math.radians(a))
        z = 0.76 + math.hypot(x, d) * math.tan(math.radians(p))
        return Bearing(t + i / 15, side, a, p, d, x, z)

    return [point(i) for i in range(n)]


def previous(side):
    return arc(0.2, side, (15, 20), (5, 26), (6, 2)) + arc(
        1, -side, (18, 22), (24, 6), (2, 6)
    )


class WingTest(unittest.TestCase):
    def test_central_lob_requires_a_quiet_released_tail(self):
        for side in (-1, 1):
            prior = previous(side)
            rise = arc(3, side, (10, 2), (6, 40), (5.6, 3.2))
            rows = prior + rise
            (q,) = recover(tape(rows))
            self.assertEqual(q["evidence"], "unanswered_high_lob")
            self.assertEqual(q["side"], "near" if side > 0 else "far")
            self.assertFalse(q["confirmed"] or q["scoreEligible"])
            self.assertGreaterEqual(q["availableAt"], rise[-1].t + 2.8 + 0.2 - 1e-6)
            self.assertEqual(list(recover(tape(rows, through=6.2))), [])
            reply = arc(6, -side, (-5, 0), (26, 13), (2, 3), 4)
            self.assertEqual(list(recover(tape(rows + reply))), [])
            late = [replace(p, t=p.t + 1) for p in reply]
            self.assertEqual(list(recover(tape(rows + late))), [q])
            lateral = [replace(p, az=35) for p in rise]
            self.assertEqual(list(recover(tape(prior + lateral))), [])

    def test_wide_descent_requires_depth_and_opposing_history(self):
        prior = previous(-1)
        flight = arc(3, -1, (-5, 15), (18, 8), (8, 6))
        (q,) = recover(tape(prior + flight))
        self.assertEqual((q["evidence"], q["side"]), ("deep_wide_exit", "far"))
        for rows in (
            flight,
            prior + [replace(p, depth=math.nan) for p in flight],
            prior + [replace(p, pitch=15) for p in flight],
        ):
            self.assertEqual(list(recover(tape(rows))), [])

    def test_deep_retrieval_differs_from_a_return(self):
        drive = previous(1) + arc(3, 1, (5, 9), (11, 13), (4, 8.8))
        pickup = arc(4.6, 1, (8, 10), (-1, 3), (6.5, 6), 4)
        (q,) = recover(tape(drive + pickup))
        self.assertEqual((q["evidence"], q["side"]), ("retreating_lift", "near"))
        self.assertEqual(
            list(recover(tape(drive + [replace(p, pitch=18) for p in pickup]))), []
        )

    def test_elevated_side_exit_requires_detached_handling(self):
        high = previous(-1) + arc(3, -1, (-22, -17), (13, 6), (6.5, 8.4))
        loose = arc(4.3, -1, (-10, 9), (1, -3), (8.5, 7))
        pieces = arc(4.3, -1, (-21, -20), (9, 8), (7, 7.1), 3) + arc(
            5.1, -1, (-22, -27), (7, 5), (7, 7.3), 3
        )
        for tail in (loose, pieces):
            (q,) = recover(tape(high + tail))
            self.assertEqual(
                (q["evidence"], q["side"]), ("deep_exit_before_handling", "near")
            )
        for tail in ([], pieces[:3], [replace(p, side=1) for p in loose]):
            self.assertEqual(list(recover(tape(high + tail))), [])

    def test_reappearance_near_the_back_followed_by_collection(self):
        back = previous(-1) + arc(3, -1, (-17, -10), (4, 8), (5, 6))
        toss = arc(4, -1, (-10, -13), (0, 15), (9.5, 6.5))
        catch = arc(4.6, -1, (-13, -11), (15, 5), (6.5, 6.4))
        (q,) = recover(tape(back + toss + catch))
        self.assertEqual((q["evidence"], q["side"]), ("deep_collection", "near"))
        self.assertEqual(list(recover(tape(back + toss))), [])
        shallow = [replace(p, depth=4) for p in toss + catch]
        self.assertEqual(list(recover(tape(back + shallow))), [])
