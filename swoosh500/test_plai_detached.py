"""Synthetic weak finishes, mirrored halves, and deadline integrity."""

import unittest
from dataclasses import replace

from .plai_detached import reconsider
from .plai_rig_exchange import Bearing, winner
from .test_plai_rig_exchange import tape


class DetachedTests(unittest.TestCase):
    def history(self, side, post):
        if post:
            a = [Bearing(i / 30, side, side * (42 + i * 7), 1) for i in range(6)]
            b = [
                Bearing(0.4 + i / 30, -side, -side * 25, -3, 2.7 - i * 0.08, 1, 0.6)
                for i in range(5)
            ]
        else:
            a = [Bearing(i / 30, side, 4, 18, 1 + i * 0.25, 0, 1.6) for i in range(6)]
            b = [
                Bearing(0.4 + i / 30, -side, 3, 8, 6 + i * 0.1, 0, 1.5 - i * 0.06)
                for i in range(5)
            ]
        e = {
            "start": 0,
            "t": b[-1].t,
            "availableAt": 2.6,
            "side": winner(-side),
            "evidence": "low_after_return" if post else "lost_flight",
        }
        return a, b, e

    def test_both_signs_and_types_preserve_publication_time(self):
        for s in (1, -1):
            for post in (True, False):
                a, b, e = self.history(s, post)
                q = reconsider(tape(a + b), e)
                self.assertEqual(
                    q["evidence"], "detached_reversal" if post else "detached_crossing"
                )
                self.assertEqual(q["availableAt"], e["availableAt"])
                self.assertEqual(q["previousSide"], e["side"])
                self.assertEqual(q["side"], winner(s))
                self.assertFalse(q["confirmed"] or q["scoreEligible"])
                self.assertEqual(
                    q, reconsider(tape(a + b + [Bearing(2.5, s, 1, 1)]), e)
                )

    def test_plausible_flight_and_insufficient_evidence_unchanged(self):
        a, b, e = self.history(1, False)
        for rows in [
            a + [replace(p, depth=p.depth / 2) for p in b],
            a + [replace(p, height=1 + i * 0.1) for i, p in enumerate(b)],
            a + b[-3:],
            a + b + [Bearing(1, 1, 10, 20)],
        ]:
            self.assertIs(reconsider(tape(rows), e), e)
        for other in [
            dict(e, confirmed=True),
            dict(e, evidence="angular_double_bounce"),
            dict(e, availableAt=1.9),
        ]:
            self.assertIs(reconsider(tape(a + b), other), other)
