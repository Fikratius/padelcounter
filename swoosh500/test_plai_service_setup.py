"""Synthetic tests for service-formation veto. No review files required."""

import unittest
from copy import deepcopy

from .plai_service_setup import reason


def pose(t, forward_side=1, depths=(3.0, 7.3, 7.8, 8.0)):
    athletes = [
        {"side": h, "observed": True, "xy": [x, 10 + h * d]}
        for x, h, d in zip(
            (2, 8, 2, 8),
            (forward_side, forward_side, -forward_side, -forward_side),
            depths,
        )
    ]
    packet = {"t": t, "readyAt": t + 0.2, "players": athletes}
    return {"t": t, "readyAt": t + 0.2, "players": packet}


class ServiceVetoTest(unittest.TestCase):
    def setUp(self):
        self.event = {
            "t": 10.0,
            "availableAt": 12.0,
            "halves": 3,
            "evidence": "lost_flight",
        }
        self.rows = [pose(t) for t in (9.0, 9.8, 10.2, 10.4, 10.6)]

    def test_same_on_either_end(self):
        for h in (1, -1):
            rows = [pose(row["t"], h) for row in self.rows]
            self.assertEqual(reason(self.event, rows), "service_formation_reset")

    def test_no_action_on_strong_evidence(self):
        for update in (
            {"confirmed": True},
            {"scoreEligible": True},
            {"impact": "floor"},
            {"halves": 6},
        ):
            self.assertIsNone(reason(dict(self.event, **update), self.rows))

    def test_no_peek_at_delayed_optical_or_pose_packets(self):
        for delayed in ("row", "players"):
            rows = deepcopy(self.rows)
            obj = rows[-1] if delayed == "row" else rows[-1]["players"]
            obj["readyAt"] = self.event["availableAt"] + 0.01
            self.assertIsNone(reason(self.event, rows))
            self.assertIsNone(reason(self.event, rows[:-1]))
        self.assertEqual(
            reason(self.event, self.rows + [pose(12.2), pose(12.4)]),
            reason(self.event, self.rows),
        )

    def test_no_setup_when_both_attack_or_forward_team_switches(self):
        for changed in (pose(10.6, -1), pose(10.6, depths=(3.0, 3.5, 8.0, 8.0))):
            self.assertIsNone(reason(self.event, self.rows[:-1] + [changed]))
        self.assertIsNone(reason(self.event, self.rows[2:]))
        self.assertIsNone(reason(self.event, []))

    def test_no_vote_for_missing_predicted_or_repeated_player_samples(self):
        self.rows[-1]["players"]["players"][1]["observed"] = False
        self.assertIsNone(reason(self.event, self.rows))
        self.rows[-1]["players"] = self.rows[-2]["players"]
        self.assertIsNone(reason(self.event, self.rows))

    def test_loft_needs_sustained_setup_and_weak_high_exit(self):
        rows = [pose(6 + i / 5) for i in range(20)]
        self.assertIsNone(reason(self.event, rows))
        loft = dict(self.event, evidence="high_wide_exit")
        self.assertEqual(reason(loft, rows), "loft_during_service_setup")
        self.assertIsNone(reason(loft, rows[-10:]))


if __name__ == "__main__":
    unittest.main()

    def test_only_weak_calls_are_vetoed_before_the_score(self):
        from .plai_metric_review import review

        q = self.event
        self.assertEqual(review(None, {}, [], [q], []), ([q], []))
        kept, removed = review(None, {}, [], [q], [], poses=self.rows)
        self.assertEqual(kept, [])
        self.assertEqual(removed[0]["reason"], "service_setup")
        self.assertEqual(removed[0]["availableAt"], q["availableAt"])
        strong = dict(q, metricContact=10)
        self.assertEqual(
            review(None, {}, [], [], [strong], poses=self.rows), ([strong], [])
        )

    def test_continuity_mode_rejects_journal_bypass(self):
        from pathlib import Path

        from .swoosh import run

        for fields in (
            {"optical": Path("rays")},
            {"pixels": Path("pixels"), "phase_only": True},
            {"pixels": Path("pixels"), "keep_raw_rays": True},
        ):
            with self.assertRaisesRegex(ValueError, "filtered virtual"):
                run(None, None, ball_continuity=True, **fields)
