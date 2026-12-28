"""Synthetic lob exits. No real match labels or times."""

from dataclasses import replace
from unittest import TestCase

from .plai_lob_track import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


class LobTests(TestCase):
    def setUp(self):
        self.play = [Bearing(i / 30, 1, 20 - i, 15 + i) for i in range(8)]
        self.lift = [Bearing(1 + i / 30, -1, 10 + i, 18 + 3 * i) for i in range(7)]
        self.drop = [Bearing(2 + i / 30, 1, 60 - 2 * i, 32 - 3 * i) for i in range(11)]

    def test_unseen_apex_does_not_certify_the_contact(self):
        for side in (-1, 1):
            rows = [
                replace(p, side=side * p.side, az=-p.az)
                for p in self.play + self.lift + self.drop
            ]
            [event] = recover(tape(rows))
            self.assertEqual(event["side"], "near" if side == -1 else "far")
            self.assertFalse(event["scoreEligible"] or event["confirmed"])
            self.assertAlmostEqual(event["t"], rows[-1].t)
            self.assertGreaterEqual(event["availableAt"], rows[-1].t + 1.7)
            self.assertFalse(list(recover(tape(rows, through=4))))
            self.assertEqual(
                [event], list(recover(tape(rows + [Bearing(5, side, 5, 20)])))
            )

    def test_sparse_or_contradictory_trajectories_do_not_award(self):
        for drop in [
            self.drop[:5],
            [replace(p, side=-1) for p in self.drop],
            [replace(p, az=65) for p in self.drop],
            [replace(p, t=p.t + 1) for p in self.drop],
            self.drop + [Bearing(2.4, 1, 39, -6)],
            self.drop + [Bearing(2.4, 1, 39, 10)],
            self.drop + [Bearing(3, -1, 10, 7)],
            self.drop + [Bearing(3, 1, 50, 20)],
        ]:
            self.assertFalse(list(recover(tape(self.play + self.lift + drop))))
        self.assertFalse(list(recover(tape(self.lift + self.drop))))
        self.assertFalse(list(recover(tape(self.play + self.lift[:4] + self.drop))))

    def test_tie_never_overwrites_earlier_or_contact_decisions(self):
        from .plai_reply import _prefer_tracked_lob

        [lob] = recover(tape(self.play + self.lift + self.drop))
        lost = dict(lob, evidence="lost_flight", side="near")
        self.assertEqual(_prefer_tracked_lob([lost, lob]), [lob, lost])
        for keep in (
            dict(lost, t=lob["t"] - 0.01),
            dict(lost, availableAt=lob["availableAt"] - 0.01),
            dict(lost, evidence="angular_double_bounce"),
        ):
            self.assertEqual(_prefer_tracked_lob([keep, lob]), [keep, lob])
