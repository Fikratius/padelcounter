"""Angular associations at one post, without match-specific fixtures."""

import unittest
from dataclasses import replace

from .plai_post_drop import handoff, recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def strokes():
    lead = [Bearing(i / 30, 1, i, 15) for i in range(12)]
    outgoing = [Bearing(1 + i / 30, -1, 20 + 5 * i, 8 + i) for i in range(12)]
    incoming = [Bearing(1.6 + i / 30, 1, 68 - 3 * i, 8 - 2 * i) for i in range(7)]
    return lead, outgoing, incoming


class HandoffTests(unittest.TestCase):
    def test_replay_clock_mirrors_and_occlusion(self):
        a, b, c = strokes()
        for sign in (-1, 1):
            for post in (-1, 1):
                rows = [
                    replace(q, side=q.side * sign, az=q.az * post) for q in a + b + c
                ]
                [e] = recover(tape(rows))
                self.assertEqual(e["side"], "far" if sign > 0 else "near")
                self.assertEqual(e["evidence"], "unsupported_post_drop")
                self.assertFalse(e["scoreEligible"] or e["confirmed"])
                self.assertEqual(e["t"], c[0].t)
                self.assertGreaterEqual(e["availableAt"], c[-1].t + 1.6)
                self.assertFalse(
                    list(recover(tape(rows, through=e["availableAt"] - 0.3)))
                )
                self.assertEqual(
                    [e], list(recover(tape(rows + [Bearing(5, 1, 10, 25)])))
                )

    def test_same_track_requires_motion_and_opposite_side(self):
        _a, b, c = strokes()
        self.assertFalse(list(recover(tape(b + c))))
        for edited in (
            [replace(q, az=70) for q in b],
            [replace(q, side=1) for q in b],
            [replace(q, az=-q.az) for q in b],
            [replace(q, pitch=5) for q in b],
        ):
            self.assertIsNone(handoff(edited, c))

    def test_valid_reacquisition_wins_over_post_hypothesis(self):
        a, b, c = strokes()
        for edited in (
            [*c[:-1], replace(c[-1], depth=2.4, height=0.4)],
            [*c[:-1], replace(c[-1], pitch=1.5)],
            [*c[:3], replace(c[3], pitch=7), *c[4:]],
            [replace(q, t=q.t + 1) for q in c],
            [*c, Bearing(2.3, 1, 30, 17)],
            [*c, Bearing(2.55, -1, 30, 17)],
        ):
            self.assertFalse(list(recover(tape(a + b + edited))))

    def test_occluded_low_arc_is_separate_from_immediate_return(self):
        a, b, _ = strokes()
        arc = [Bearing(2 + i / 30, 1, 36 - i, -0.08 * (i - 6) ** 2) for i in range(13)]
        [e] = recover(tape(a + b + arc))
        self.assertEqual(e["evidence"], "detached_low_arc")
        self.assertEqual(e["side"], "far")
        for edited in (
            [replace(q, t=q.t - 0.4) for q in arc],
            [replace(q, depth=6) for q in arc],
            [replace(q, pitch=10) for q in arc],
            [replace(q, pitch=-2) for q in arc],
        ):
            self.assertIsNone(handoff(b, edited))
