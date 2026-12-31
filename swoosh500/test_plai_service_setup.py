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


def _track(start, count, side=1, depth=3.0, speed=1.0):
    return {
        start + i: {
            "t": (start + i) / 30,
            "readyAt": (start + i) / 30 + 0.3,
            "side": side,
            "lateral": 0.0,
            "height": 0.5,
            "depth": depth + speed * i / 30,
        }
        for i in range(count)
    }


class BallHandlingTest(unittest.TestCase):
    def setUp(self):
        self.event = {
            "t": 10.0,
            "availableAt": 12.0,
            "evidence": "lost_flight",
            "half": 1,
        }
        self.slow = {"a": _track(246, 8), "b": _track(294, 7, -1)}
        self.rows = [pose(t) for t in (10.2, 10.4, 10.6)]
        self.deep = {
            "a": {**_track(230, 8, depth=6.9, speed=9), **_track(294, 7, depth=8)}
        }
        self.low = dict(self.event, evidence="low_after_return")

    def test_slow_only_and_only_in_continuity_mode(self):
        from .plai_metric_review import review

        q = self.event
        self.assertEqual(review(None, self.slow, [], [q], []), ([q], []))
        kept, blocked = review(None, self.slow, [], [q], [], poses=[])
        self.assertEqual(kept, [])
        self.assertEqual(blocked[0]["metricReason"], "slow_ball_handling")
        self.assertEqual(blocked[0]["availableAt"], 12.0)
        for update in (
            {"confirmed": True},
            {"manual": True},
            {"metricContact": 10.0},
            {"impact": "floor"},
            {"scoreEligible": True},
            {"evidence": "metric_net_turn"},
        ):
            item = dict(q, **update)
            self.assertEqual(
                review(None, self.slow, [], [item], [], poses=[]), ([item], [])
            )

    def test_no_invention_from_duplicate_or_sparse_ranges(self):
        from .plai_metric_review import _handling_reason

        one = _track(286, 14)
        for sparse in ({"a": one, "b": one}, {"a": _track(281, 20)}, {}):
            self.assertIsNone(_handling_reason(self.event, sparse, []))
        self.slow["b"][300]["readyAt"] = 12.01
        self.assertIsNone(_handling_reason(self.event, self.slow, []))

    def test_fast_leg_in_either_view_protects_live_exchange(self):
        from .plai_metric_review import _handling_reason

        self.slow["c"] = _track(267, 9, speed=13)
        self.assertIsNone(_handling_reason(self.event, self.slow, []))

    def test_deep_collection_needs_one_end_and_real_setup(self):
        from .plai_metric_review import _handling_reason

        for side in (-1, 1):
            for point in self.deep["a"].values():
                point["side"] = side
            q = dict(self.low, half=side)
            self.assertEqual(
                _handling_reason(q, self.deep, self.rows), "deep_ball_collection"
            )
            for rival in (_track(279, 1, -side), _track(279, 1, side, depth=1)):
                self.assertIsNone(
                    _handling_reason(q, dict(self.deep, b=rival), self.rows)
                )
            self.assertIsNone(
                _handling_reason(q, self.deep, self.rows[:-1] + [self.rows[1]])
            )
            self.assertIsNone(
                _handling_reason(q, self.deep, self.rows[:-1] + [pose(11.0)])
            )
            self.assertIsNone(_handling_reason(q, self.deep, []))

    def test_release_time_and_missing_players(self):
        from .plai_metric_review import _handling_reason

        for key in ("optical", "pose", "unobserved"):
            rows = deepcopy(self.rows)
            if key == "unobserved":
                rows[-1]["players"]["players"][2]["observed"] = False
            elif key == "optical":
                rows[-1]["readyAt"] = 12.1
            else:
                rows[-1]["players"]["readyAt"] = 12.1
            self.assertIsNone(_handling_reason(self.low, self.deep, rows))
        extended = self.rows + [pose(13.0)]
        self.assertEqual(
            _handling_reason(self.low, self.deep, extended), "deep_ball_collection"
        )


class PassingShotTest(unittest.TestCase):
    @staticmethod
    def example(s):
        def arc(i, n, half, d, v, z, dz):
            run = _track(i, n, half, d, v)
            for k, point in run.items():
                point["height"] = z + dz * (k - i)
            return run

        play = (
            arc(124, 8, s, 2, 12, 1.3, -0.01)
            | arc(154, 8, -s, 1.2, 12, 1.6, -0.02)
            | arc(178, 9, -s, 4.2, -12, 1.7, -0.04)
            | arc(192, 8, s, 1.2, 12, 1.2, -0.14)
            | arc(216, 16, s, 6, 7, 1.3, -0.07)
            | arc(292, 9, s, 8, 1, 0.5, -0.04)
        )
        q = {
            "half": s,
            "side": "near" if s == 1 else "far",
            "t": 10.0,
            "start": 4.0,
            "availableAt": 12.0,
            "halves": 4,
            "scoreEligible": False,
            "evidence": "low_after_return",
        }
        return q, {"a": play}

    def test_collection_time_does_not_replace_the_point(self):
        from .plai_metric_review import review

        for sign in (-1, 1):
            q, tr = self.example(sign)
            kept, removed = review(
                None, tr, [], [q], [], poses=[pose(t) for t in (10.2, 10.4, 10.6)]
            )
            self.assertFalse(removed)
            (item,) = kept
            self.assertEqual(item["evidence"], "pass_before_collection")
            self.assertEqual(item["t"], 231 / 30)
            self.assertEqual(item["side"], q["side"])
            self.assertEqual(item["availableAt"], q["availableAt"])
            self.assertEqual(item["collectionAt"], q["t"])
            self.assertFalse(item["confirmed"] or item["scoreEligible"])

    def test_late_crossing_service_and_reply(self):
        from .plai_metric_review import _before_collection

        q, tr = self.example(1)
        for override in (
            {"weakServe": True},
            {"serve": True},
            {"confirmed": True},
            {"side": "far"},
            {"start": 8.0},
            {"manual": True},
        ):
            self.assertIsNone(_before_collection(dict(q, **override), tr))
        self.assertIsNone(_before_collection(q, dict(tr, b=_track(261, 3, -1))))
        self.assertIsNone(_before_collection(q, dict(tr, b=_track(261, 3, 1, depth=1))))
        for i in range(178, 187):
            tr["a"][i]["readyAt"] = 12.01
        self.assertIsNone(_before_collection(q, tr))

    def test_competing_trajectory_is_filtered_by_release(self):
        from .plai_metric_review import _before_collection

        q, tr = self.example(1)
        tr["b"] = _track(212, 6, -1)
        self.assertIsNone(_before_collection(q, tr))
        for row in tr["b"].values():
            row["readyAt"] = 12.01
        self.assertEqual(_before_collection(q, tr)["t"], 231 / 30)

    def test_front_pair_switch_is_not_a_held_setup(self):
        from .plai_metric_review import _waiting_for_serve

        rows = [pose(10.2), pose(10.4, -1), pose(10.6)]
        self.assertFalse(_waiting_for_serve(rows, 10, 12))
        self.assertTrue(_waiting_for_serve(rows + [pose(10.8), pose(11.0)], 10, 12))


class RestartTest(unittest.TestCase):
    def quiet(self, h):
        event = {
            "t": 10.0,
            "start": 7.0,
            "availableAt": 12.8,
            "side": "far" if h == 1 else "near",
            "evidence": "quiet_after_exchange",
            "scoreEligible": False,
        }
        rows = [
            pose(i / 5, h, (3.0, 7.5, 7.8, 5.8 if i in (52, 53, 54, 55) else 7.0))
            for i in range(40, 63)
        ]
        return event, rows

    def handoff(self, h):
        event = {
            "t": 10.0,
            "start": 7.8,
            "lowAt": 8.9,
            "availableAt": 12.0,
            "side": "near" if h == 1 else "far",
            "evidence": "diagonal_no_return",
            "scoreEligible": False,
        }
        rows = [pose(i / 5, h, (5.8, 7.6, 7.3, 7.3)) for i in range(37, 43)]
        rows.extend(
            pose(i / 5, h, (4.9 if i == 47 else 5.7, 7.1, 7.3, 6.6))
            for i in range(46, 50)
        )
        return event, rows

    def test_sustained_setup_either_direction(self):
        for h in (-1, 1):
            e, rows = self.quiet(h)
            self.assertEqual(reason(e, rows), "held_service_formation")
            self.assertIsNone(reason(dict(e, side="near" if h == 1 else "far"), rows))
            self.assertIsNone(reason(e, rows[:16]))
            self.assertIsNone(reason(e, rows[:6] + [pose(9.2, -h)] + rows[7:]))
            self.assertIsNone(
                reason(e, rows[:6] + [pose(9.2, h, (2.0, 5.0, 8.0, 8.0))] + rows[7:])
            )

    def test_diagonal_both_senders_deep_and_receiver_stays_ahead(self):
        for h in (-1, 1):
            e, rows = self.handoff(h)
            self.assertEqual(reason(e, rows), "deep_cross_court_handoff")
            self.assertIsNone(reason(dict(e, side="far" if h == 1 else "near"), rows))
            self.assertIsNone(reason(e, rows[:-1]))
            self.assertIsNone(reason(dict(e, lowAt=7.0), rows))
            self.assertIsNone(reason(dict(e, lowAt=None), rows))
            for bad in [pose(9.6, -h), pose(9.6, h, (2.0, 8.0, 7.0, 8.0))]:
                self.assertIsNone(reason(e, rows[:-2] + [bad, rows[-1]]))
            # The serving side already has a partner at the net.
            self.assertIsNone(reason(e, [pose(i / 5, -h) for i in range(37, 50)]))

    def test_no_veto_on_protected_events(self):
        for e, rows in [self.quiet(1), self.handoff(1)]:
            for change in (
                {"confirmed": True},
                {"scoreEligible": True},
                {"impact": "net"},
                {"halves": 6},
                {"manual": True},
                {"metricContact": 9.9},
                {"evidence": "lost_flight"},
                {"start": 10.0},
            ):
                self.assertIsNone(reason(dict(e, **change), rows))

    def test_no_delayed_or_synthetic_or_repeated_packets(self):
        for k in ("row", "players", "prediction", "duplicate"):
            e, rows = self.handoff(1)
            if k == "row":
                rows[-1]["readyAt"] = 12.3
            if k == "players":
                rows[-1]["players"]["readyAt"] = 12.3
            if k == "prediction":
                rows[-1]["players"]["players"][0]["observed"] = False
            if k == "duplicate":
                rows[-1]["players"] = rows[-2]["players"]
            self.assertIsNone(reason(e, rows))


if __name__ == "__main__":
    unittest.main()
