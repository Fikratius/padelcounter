import unittest
from dataclasses import replace
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape
from .plai_phases import timeline, veto, rescue, reconcile


def flight(start, n, side, low=-7, high=19):
    return [
        Bearing(start + i / 30, side, 0, low + (high - low) * i / (n - 1))
        for i in range(n)
    ]


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.proposal = dict(t=2.0, availableAt=4.0, evidence="lost_flight", side="far")
        self.passages = flight(0.1, 15, 1) + flight(0.75, 12, -1) + flight(1.5, 16, 1)

    def test_continued_transfer_by_deadline_only(self):
        late = flight(4, 8, -1, 15, 30) + flight(4.5, 10, 1)
        self.assertIsNone(veto(tape(self.passages + late), self.proposal))
        active = flight(2.4, 8, -1, 15, 30) + flight(3.1, 10, 1)
        self.assertEqual(
            veto(tape(self.passages + active), self.proposal), "rally_continues"
        )
        self.assertIsNone(
            veto(tape(self.passages + active), dict(self.proposal, availableAt=3))
        )

    def test_no_score_from_rolling_ball(self):
        for side in (-1, 1):
            sensor = tape(flight(0.1, 56, side, -6, 2))
            accepted, rejected = reconcile(sensor, [self.proposal], [])
            self.assertEqual(accepted, [])
            self.assertEqual(rejected[0]["reason"], "one_side_handling")
            self.assertEqual(list(rescue(sensor)), [])

    def test_quiet_requires_full_observation_and_evidence(self):
        self.assertEqual(list(rescue(tape(self.passages, through=3))), [])
        self.assertEqual(list(rescue(tape(self.passages[-16:]))), [])
        rows = flight(0.1, 16, -1) + flight(0.8, 17, 1) + flight(1.7, 14, -1)
        [event] = list(rescue(tape(rows)))
        self.assertEqual(event["side"], "far")
        self.assertFalse(event["scoreEligible"])
        self.assertGreaterEqual(event["availableAt"] - event["t"], 2.6)
        [reverse] = list(rescue(tape([replace(p, side=-p.side) for p in rows])))
        self.assertEqual(reverse["side"], "near")
        reply = flight(3.2, 8, 1, 9, 29)
        [revised] = list(rescue(tape(rows + reply)))
        self.assertEqual(revised["t"], reply[-1].t)
        self.assertEqual(revised["side"], "near")
        self.assertEqual(list(rescue(tape(rows + reply, through=5))), [])

    def test_published_first_wins_and_score_never_backdates(self):
        s = tape(self.passages)
        calls, no = reconcile(
            s, [dict(self.proposal, availableAt=4.2)], [self.proposal]
        )
        self.assertEqual(calls, [self.proposal])
        self.assertEqual(no[0]["reason"], "same_exchange")
        log = list(timeline(s, calls, no))
        self.assertEqual(
            [p["phase"] for p in log],
            ["preparation", "rally", "settling", "point", "preparation"],
        )
        self.assertEqual(log[3]["at"], 4.0)
        self.assertEqual([q["at"] for q in log], sorted(q["at"] for q in log))

    def test_stale_reply_cannot_reopen_a_published_point(self):
        s = tape(self.passages)
        point = self.proposal
        normal = list(timeline(s, [point], []))
        for reason in ("rally_continues", "one_side_handling"):
            for contact, release in ((1.2, 4.5), (2, 4.3), (2.1, 4)):
                late = dict(t=contact, availableAt=release, reason=reason)
                self.assertEqual(list(timeline(s, [point], [late])), normal)
        fresh = dict(t=4.7, availableAt=5.1, reason="rally_continues")
        self.assertIn(
            "rally_continues", [e["reason"] for e in timeline(s, [point], [fresh])]
        )
        early = dict(t=1.2, availableAt=3.8, reason="rally_continues")
        before = [e for e in timeline(s, [], [early]) if e["at"] < 4]
        self.assertEqual(
            before, [e for e in timeline(s, [point], [early]) if e["at"] < 4]
        )
        self.assertIn("rally_continues", [e["reason"] for e in before])

    def test_gap_alone_cannot_award_point(self):
        s = tape(self.passages + flight(3.2, 12, -1))
        labels = [r["phase"] for r in timeline(s, [], [])]
        self.assertNotIn("point", labels)
        self.assertEqual(labels.count("rally"), 2)
        self.assertEqual(labels[-1], "preparation")
