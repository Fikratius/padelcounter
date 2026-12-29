"""Player-only walk observations and the contact/publication distinction."""

import unittest

from .observed_ends import walks
from .swoosh import scoreboard


def tick(t, *positions):
    players = [
        {"xy": [x, y + 10], "side": 1 if y > 0 else -1, "observed": True}
        for x, y in positions
    ]
    return {
        "t": t,
        "readyAt": t + 0.2,
        "players": {"t": t, "readyAt": t + 0.1, "players": players},
    }


def walk():
    formed = [(3, -5), (7, -6), (4, 5), (7, 6)]
    posts = [(0.5, -2), (9.5, -2), (1, 2), (9, 2)]
    return [
        tick(0, *formed),
        tick(1, *posts),
        tick(1.2, *posts),
        tick(1.4),
        tick(1.6, *posts),
        tick(2.5, *formed),
    ]


def event(t, at):
    return {"t": t, "availableAt": at, "side": "near", "scoreEligible": False}


class EndChanges(unittest.TestCase):
    def test_wait_for_formation_and_delivery(self):
        rows = walk()
        self.assertEqual(list(walks(rows[:-1])), [])
        self.assertEqual(list(walks(rows)), [2.7])
        self.assertEqual(list(walks(rows[1:])), [])
        for row in rows:
            row["players"]["players"] = [
                p for p in row["players"]["players"] if p["xy"][0] < 8
            ]
        self.assertEqual(list(walks(rows)), [])

    def test_no_double_change_and_no_retroactive_award(self):
        events = [
            event(0, 3),
            event(5, 6),
            event(10, 11),
            event(15, 16),
            event(20, 21),
            event(25, 26),
        ]
        scores, _ = scoreboard(events, False, swaps=[2.7])
        self.assertEqual([s["team"] for s in scores], [0, 1, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            scoreboard(events, True, swaps=[2.7])

    def test_reject_late_or_invalid_silhouette(self):
        rows = walk()
        rows[-1]["players"]["readyAt"] = 4.0
        with self.assertRaises(ValueError):
            list(walks(rows))

    def test_team_metrics_require_independent_pair_labels(self):
        from .plai_transfer_audit import team_metrics

        calls = [event(1, 2), event(7, 8)]
        labels = [
            {
                "kind": "point",
                "t": t,
                "team": team,
                "nearTeam": team,
                "confidence": "high",
                "side": "near",
            }
            for t, team in ((1, 0), (7, 1))
        ]
        window = {"labels": labels, "bounds": [0, 10]}
        scores, _ = scoreboard(calls, False)
        self.assertEqual(team_metrics(calls, scores, window)["correct"], 1)
        scores, _ = scoreboard(calls, False, [4.0])
        self.assertEqual(team_metrics(calls, scores, window)["correct"], 2)
        labels[-1]["team"] = 0
        with self.assertRaises(ValueError):
            team_metrics(calls, scores, window)
        labels[-1].pop("team")
        self.assertIsNone(team_metrics(calls, scores, window))


class SlowExchange(unittest.TestCase):
    @staticmethod
    def sequence(outgoing=((1, -1), (9, 1)), returning=((1, 1), (9, -1)), pause=22):
        deep = [(3, -5), (7, -6), (4, 5), (7, 6)]
        steps = [deep] + [outgoing] * 5 + [()] * pause + [returning] * 4 + [deep] * 10
        return [tick(i / 5, *points) for i, points in enumerate(steps)]

    def test_opposite_paths_release_once_when_teams_are_back(self):
        rows = self.sequence()
        self.assertEqual(list(walks(rows)), [rows[-10]["readyAt"]])
        self.assertEqual(list(walks(rows, slow=False)), [])
        self.assertEqual(list(walks(rows[:-10])), [])
        self.assertEqual(list(walks(rows[1:])), [])

    def test_no_swap_on_retrieval_or_missing_observations(self):
        for rows in [
            self.sequence(returning=((1, -1), (9, 1))),
            self.sequence(outgoing=((1, -1),)),
            self.sequence(returning=((9, -1),)),
            self.sequence(pause=65),
            self.sequence()[:7] + self.sequence()[27:],
            self.sequence()[:1] + self.sequence()[3:],
        ]:
            self.assertEqual(list(walks(rows)), [])
