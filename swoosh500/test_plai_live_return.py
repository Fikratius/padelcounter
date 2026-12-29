"""Synthetic trajectories for short transfer and continuing-play guards."""

import unittest
from dataclasses import replace

from .plai_live_return import _broken_descent, _lift_and_reply, filter_returns
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def arc(t, side, az, pitch, depth, z):
    def lerp(bounds, i):
        return bounds[0] + (bounds[1] - bounds[0]) * i / 5

    return [
        Bearing(
            t + i / 30,
            side,
            lerp(az, i),
            lerp(pitch, i),
            lerp(depth, i),
            1.5,
            lerp(z, i),
        )
        for i in range(6)
    ]


def proposal(kind):
    return {
        "t": 5.0,
        "availableAt": 7.5,
        "evidence": kind,
        "side": "near",
        "scoreEligible": False,
    }


class LiveReviewTests(unittest.TestCase):
    def setUp(self):
        self.shot = arc(5.5, 1, (10, 15), (10, 30), (6, 2), (1.2, 2.1))
        self.arrival = arc(6, -1, (9, 17), (28, 3), (2, 6), (2.0, 1.0))

    def test_crossing_requires_both_halves_and_a_real_deadline(self):
        rows = self.shot + self.arrival
        q = proposal("lost_flight")
        previous = {"availableAt": 9, "reason": "unrelated"}
        kept, rejected = filter_returns(tape(rows), [q], [previous])
        self.assertFalse(kept)
        self.assertEqual(
            rejected,
            [dict(q, reason="rally_continues", check="high_exchange"), previous],
        )
        self.assertNotIn("reason", q)
        early = dict(q, availableAt=6.25)
        self.assertEqual(filter_returns(tape(rows), [early], []), ([early], []))
        for later in (
            self.arrival[:3],
            [replace(x, side=1) for x in self.arrival],
            [replace(x, depth=float("nan")) for x in self.arrival],
            [replace(x, pitch=24) for x in self.arrival],
        ):
            self.assertEqual(
                filter_returns(tape(self.shot + later), [q], []), ([q], [])
            )

    def test_no_override_of_confirmed_or_contact_based_calls(self):
        base = proposal("interrupted_return")
        for key in ("confirmed", "manual", "scoreEligible", "impact"):
            q = dict(base, **{key: True})
            self.assertEqual(
                filter_returns(tape(self.shot + self.arrival), [q], []), ([q], [])
            )

    def test_single_loft_only_after_recent_point_and_without_a_return(self):
        q = proposal("angular_floor_tail")
        prior = {"t": 0.5, "availableAt": 4, "evidence": "projected_net_stop"}
        src = arc(2, -1, (8, 12), (8, 38), (5, 1.5), (1, 2.3))
        dst = arc(2.5, 1, (12, 16), (39, 12), (1.7, 4), (2.2, 1))
        kept, rejected = filter_returns(tape(src + dst), [prior, q], [])
        self.assertEqual(kept, [prior])
        self.assertEqual(rejected[0]["check"], "single_pass")
        self.assertEqual(filter_returns(tape(src + dst), [q], []), ([q], []))
        back = arc(3.2, -1, (-6, -7), (36, 9), (2, 6), (2.5, 1.1))
        self.assertEqual(
            filter_returns(tape(src + dst + back), [prior, q], []), ([prior, q], [])
        )

    def test_lateral_roll_and_detached_service_drop(self):
        q = dict(proposal("angular_double_bounce"), monoTarget=True)
        roll = arc(4.8, 1, (-16, -49), (-4, -8), (5, 4), (0.4, 0.2))
        drop = arc(6.2, 1, (2, 3), (6, -1), (6, 6), (1.3, 0.4))
        kept, rejected = filter_returns(tape(roll + drop), [q], [])
        self.assertFalse(kept)
        self.assertEqual(rejected[0]["check"], "detached_drop")
        for tracked in [dict(q, monoTarget=False), dict(q, availableAt=6.3)]:
            self.assertEqual(
                filter_returns(tape(roll + drop), [tracked], []), ([tracked], [])
            )
        approach = arc(4, -1, (1, 2), (15, 20), (5, 2), (1, 1.4))
        self.assertEqual(
            filter_returns(tape(approach + roll + drop), [q], []), ([q], [])
        )

    def test_repeated_deep_lane_requires_distinct_pass(self):
        q = proposal("low_after_return")
        drop = arc(2, -1, (15, 14), (-1, -4), (7, 7), (0.7, 0.3))
        pass_ = arc(3, 1, (3, 8), (7, 10), (3.5, 3), (1.1, 1.4))
        again = arc(4.8, -1, (14, 16), (-4, -1), (7, 7), (0.4, 0.6))
        end = arc(5.5, 1, (30, 36), (6, 9), (3, 3), (1.1, 1.3))
        kept, rejected = filter_returns(tape(drop + pass_ + again + end), [q], [])
        self.assertFalse(kept)
        self.assertEqual(rejected[0]["check"], "stationary_lane")
        for seq in (
            drop + again + end,
            drop + pass_ + again,
            drop + pass_ + [replace(x, lateral=-2) for x in again] + end,
        ):
            self.assertEqual(filter_returns(tape(seq), [q], []), ([q], []))


def row(t, side, depth, height, pitch):
    return Bearing(t, side, 20, pitch, depth, 1.0, height)


class TestRallyContinuation(unittest.TestCase):
    def test_unreachable_depth_before_disappearance(self):
        for side in (-1, 1):
            arc = [
                row(0, side, 3, 1.5, 14),
                row(0.1, side, 4, 1.0, 3),
                row(0.2, side, 5, 0.6, -2),
                row(0.24, side, 2, 0.3, -13),
            ]
            self.assertTrue(_broken_descent([arc]))
            # The same distance can be physically reachable over a longer interval.
            self.assertFalse(_broken_descent([arc[:-1] + [replace(arc[-1], t=0.33)]]))
            self.assertFalse(_broken_descent([arc[1:]]))
            self.assertFalse(_broken_descent([arc + [replace(arc[-1], t=0.3)]]))

    def test_repeated_returns_after_a_pickup(self):
        for side in (-1, 1):
            src = [
                row(0, side, 4, 0.4, -5),
                row(0.05, side, 3, 0.6, -3),
                row(0.1, side, 2, 1.1, 9),
                row(0.15, side, 1, 1.2, 22),
            ]
            first = [row(1 + i / 20, -side, 8 - i / 2, 1.2, 3) for i in range(6)]
            second = [replace(p, t=p.t + 2) for p in first]
            self.assertTrue(_lift_and_reply([src], [first, second]))
            self.assertFalse(_lift_and_reply([src], [first]))
            self.assertFalse(_lift_and_reply([src], [first, second[:3]]))
            for extra in (
                [replace(p, side=side) for p in second],
                [replace(p, depth=6) for p in second],
                [replace(p, height=0.2) for p in second],
            ):
                self.assertFalse(_lift_and_reply([src], [first, extra]))
            self.assertFalse(_lift_and_reply([src[:-1]], [first, second]))
