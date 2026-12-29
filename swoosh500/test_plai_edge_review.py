"""Mirrored synthetic edge flights. No recording metadata or manual results."""

import math
import unittest
from dataclasses import replace

from .plai_edge_review import recheck, recover
from .test_plai_rig_exchange import tape
from .test_plai_wing import arc, previous


def decision(side, t, **overrides):
    event = {
        "t": t,
        "start": 0.1,
        "availableAt": t + 2.2,
        "evidence": "low_after_return",
        "side": "near" if side > 0 else "far",
        "confirmed": False,
        "scoreEligible": False,
    }
    return {**event, **overrides}


class EdgeReviewTest(unittest.TestCase):
    def test_deep_lob_gap_against_floor_and_pickup(self):
        for side in (-1, 1):
            high = arc(2, -side, (-18, -14), (17, 10), (6, 7.8), 4)
            low = arc(3, -side, (-12, -13), (3, -4), (7.5, 6.8), 10)
            pickup = arc(4.2, -side, (-10, -11), (1, 2), (7, 6))
            launch = arc(1, side, (-30, -40), (12, 26), (4, 1))
            rows = launch + high + low + pickup
            call = decision(-side, pickup[-1].t)
            (q,) = recheck(tape(rows), [call])
            self.assertEqual(q["evidence"], "deep_lob_fall")
            self.assertEqual(q["side"], "near" if side > 0 else "far")
            self.assertEqual(q["t"], low[-1].t)
            self.assertEqual(q["availableAt"], call["availableAt"])
            self.assertFalse(q["scoreEligible"] or q["confirmed"])
            floor = [replace(high[-1], t=2.3, height=0.15)]
            live = arc(3.9, side, (0, 5), (14, 18), (2, 3), 4)
            for bad in (rows + floor, rows + live, launch + high + pickup):
                self.assertEqual(recheck(tape(bad), [call]), [call])
            for key in (
                "confirmed",
                "scoreEligible",
                "impact",
                "serve",
                "weakServe",
                "manual",
            ):
                protected = {**call, key: True}
                self.assertEqual(recheck(tape(rows), [protected]), [protected])

    def test_low_mono_trace_alone_cannot_prove_a_crossing(self):
        for side in (-1, 1):
            approach = arc(1, side, (25, 65), (14, 19), (4, 1))
            tail = arc(1.8, -side, (73, 72), (-4, -8), (math.nan, math.nan))
            call = decision(-side, tail[-1].t)
            (q,) = recheck(tape(approach + tail), [call])
            self.assertEqual(q["evidence"], "post_low_switch")
            self.assertEqual(q["side"], "near" if side > 0 else "far")
            self.assertEqual(q["availableAt"], call["availableAt"])
            for wrong in (
                [replace(p, depth=1.2) for p in tail],
                [replace(p, pitch=6) for p in tail],
                [replace(p, az=-p.az) for p in tail],
            ):
                self.assertEqual(recheck(tape(approach + wrong), [call]), [call])
            self.assertEqual(recheck(tape(approach + tail, through=3), [call]), [call])

    def test_post_stall_requires_released_tail(self):
        approach = arc(2, 1, (-35, -66), (34, 31), (3, 1))
        tail = arc(3, 1, (-77, -78), (3, 5), (math.nan, math.nan))
        rows = previous(1) + approach + tail
        call = decision(-1, 1.5, evidence="interrupted_return", availableAt=5.5)
        (q,) = recheck(tape(rows), [call])
        self.assertEqual((q["evidence"], q["side"]), ("post_low_stop", "near"))
        early = {**call, "availableAt": 3.3}
        self.assertEqual(recheck(tape(rows), [early]), [early])
        late = arc(5.4, -1, (1, 8), (14, 19), (4, 5))
        self.assertEqual(recheck(tape(rows + late), [call]), [q])

    def test_wide_drop_requires_released_roll_and_prior_exchange(self):
        for side in (-1, 1):
            prior = previous(side)
            descent = arc(2, side, (36, 18), (12, -2), (6, 8), 18)
            roll = arc(4, side, (12, 7), (-1, -4), (7, 7.3))
            rows = prior + descent + roll
            (q,) = recover(tape(rows))
            self.assertEqual(q["side"], "near" if side < 0 else "far")
            self.assertEqual(q["t"], descent[-1].t)
            self.assertFalse(q["scoreEligible"] or q["confirmed"])
            self.assertEqual(list(recover(tape(rows, through=5.9))), [])
            for bad in (
                prior + descent,
                prior[8:] + descent + roll,
                prior + descent + [replace(p, side=-side) for p in roll],
                prior + descent + [replace(p, pitch=20) for p in roll],
            ):
                self.assertEqual(list(recover(tape(bad))), [])


class DetachedPickupTest(unittest.TestCase):
    def test_stereo_reacquisition_by_player_requires_independent_support(self):
        from .plai_edge_review import detached_pickup

        for side in (-1, 1):
            low = arc(1, side, (55, 47), (2, -3), (3, 3), 5)
            shoulder = arc(1.5, side, (-5, 0), (9, 9), (5, 5), 7)
            rows = low + shoulder
            call = decision(side, rows[-1].t, evidence="lost_flight")
            player = {"side": side, "observed": True, "xy": [5, 10 + side * 5]}
            seen = [
                {"t": p.t, "readyAt": p.t + 0.2, "players": [player]}
                for p in (shoulder[0], shoulder[-1])
            ]
            self.assertTrue(detached_pickup(tape(rows), seen, call))
            for packets in [
                seen[:1],
                [seen[0], dict(seen[-1], readyAt=call["availableAt"] + 0.1)],
                [dict(v, players=[dict(player, observed=False)]) for v in seen],
                [dict(v, players=[dict(player, xy=[2, 10 + 5 * side])]) for v in seen],
            ]:
                self.assertFalse(detached_pickup(tape(rows), packets, call))
            for key in ("scoreEligible", "manual", "serve", "confirmed", "impact"):
                self.assertFalse(detached_pickup(tape(rows), seen, {**call, key: True}))
            for altered in [
                [replace(p, az=10) for p in low] + shoulder,
                rows[:-1] + [replace(rows[-1], height=0.2)],
                rows[:-1] + [replace(rows[-1], depth=math.nan)],
            ]:
                self.assertFalse(detached_pickup(tape(altered), seen, call))
