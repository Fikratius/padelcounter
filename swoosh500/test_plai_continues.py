"""Synthetic drifts, paired replies and release-clock boundaries."""

import unittest
from dataclasses import replace

from .plai_continues import filter_continuation
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def launch(t, side):
    return [
        Bearing(t + i / 30, side, 4, 15 + 4 * i, 4 - 0.45 * i, 0.2, 2) for i in range(5)
    ]


def decision(rows, kind="lost_flight", **changes):
    q = {"t": 2.0, "availableAt": 8.0, "evidence": kind}
    q.update(changes)
    return filter_continuation(tape(rows), [q], [])


class ContinuationTests(unittest.TestCase):
    def test_repeated_launch_both_directions(self):
        for side in (-1, 1):
            end = [Bearing(2, side, 10, 5)]
            one = launch(3, -side)
            two = launch(5, -side)
            self.assertFalse(decision(end + one)[1])
            self.assertFalse(decision(end + one + launch(5, side))[1])
            self.assertFalse(decision(end + launch(6, -side) + launch(7, -side))[1])
            rows = end + one + two
            jumps = [replace(p, lateral=4 if i % 2 else -4) for i, p in enumerate(rows)]
            self.assertFalse(decision(jumps)[1])
            mono = [replace(p, depth=float("nan")) for p in rows]
            self.assertFalse(decision(mono)[1])
            self.assertEqual(decision(rows)[1][0]["check"], "repeated_high_launch")
            for key in ("confirmed", "scoreEligible", "manual", "impact"):
                self.assertFalse(decision(rows, **{key: True})[1])

    def test_deep_lob_after_monocular_dip(self):
        approach = launch(1.5, 1)
        tip = [Bearing(2, -1, -20, -9)]
        arrival = [
            Bearing(3 + i / 30, 1, 12, 38 - 5 * i, 3.5 + 0.45 * i, 0.8, 3 - 0.15 * i)
            for i in range(6)
        ]
        kind = "low_after_return"
        self.assertFalse(decision(tip + arrival, kind)[1])
        self.assertFalse(decision(approach + tip + arrival[:4], kind)[1])
        got = decision(approach + tip + arrival, kind)[1]
        self.assertEqual(got[0]["check"], "deep_reply_after_dip")

    def test_detached_lob_tail_is_uncertain_not_a_confirmed_reply(self):
        descent = [
            Bearing(1.6 + i / 30, 1, 25, 30 - 6 * i, 2 + 0.4 * i, 0.9, 2 - 0.1 * i)
            for i in range(5)
        ]
        tail = [Bearing(1.97, 1, 60, 18), Bearing(2, 1, 62, 16)]
        self.assertFalse(decision(descent + tail)[1])
        linked = [replace(p, az=26) for p in tail]
        self.assertFalse(decision(descent + linked, "interrupted_lob")[1])
        got = decision(descent + tail, "interrupted_lob")[1]
        self.assertEqual(got[0]["reason"], "airborne_uncertain")

    def test_no_lookahead_and_stable_audit(self):
        rows = [Bearing(2, 1, 5, 5)] + launch(3, -1) + launch(5, -1)[:4]
        deadline = tape(rows).release(5.1)
        self.assertFalse(decision(rows, availableAt=deadline - 0.001)[1])
        event = {"t": 2.0, "evidence": "lost_flight", "availableAt": deadline}
        earlier = {"t": 1.0, "availableAt": 1.5}
        complete = filter_continuation(tape(rows), [event], [earlier])
        extra = [Bearing(5.14, -1, 0, 1)]
        self.assertEqual(
            complete, filter_continuation(tape(rows + extra), [event], [earlier])
        )
        self.assertFalse(complete[0])
        self.assertEqual(complete[1][0], earlier)
        self.assertEqual(complete[1][1]["availableAt"], deadline)
        self.assertNotIn("reason", event)
