"""Synthetic, mirrored end-of-rally checks without a scoreboard."""

from unittest import TestCase

from .plai_metric_review import _slow_feed, _terminal_side
from .plai_rig_exchange import Bearing, winner


class Clock:
    def __init__(self, rows=()):
        self.rows = rows

    def through(self, start, end):
        return [r for r in self.rows if start <= r.t <= end]

    def release(self, t):
        return t + 0.2


def track(side, frames, path):
    rows = {}
    for i in frames:
        depth, lateral, height = path((i - 90) / 30)
        rows[i] = {
            "t": i / 30,
            "readyAt": i / 30 + 0.3,
            "side": side,
            "camera": f"{side}:0",
            "depth": depth,
            "lateral": lateral,
            "height": height,
        }
    return rows


def call(side, kind):
    return {
        "t": 3,
        "availableAt": 5,
        "side": winner(side),
        "evidence": kind,
        "halves": 4,
        "confirmed": False,
        "scoreEligible": False,
    }


class TestTerminalSide(TestCase):
    def test_outgoing_both_ends(self):
        for s in (-1, 1):
            q = call(s, "quiet_after_exchange")
            leg = track(
                s, range(81, 91), lambda t: (0.6 - 10 * t, 1, 1.4 - t - 4.905 * t * t)
            )

            def review(q=q, leg=leg, **changes):
                return _terminal_side(dict(q, **changes), Clock(), {"a": leg}, [])

            result = review()
            self.assertEqual(result["side"], winner(-s))
            self.assertEqual(result["previousSide"], q["side"])
            self.assertEqual(result["availableAt"], 5)
            self.assertFalse(result["scoreEligible"])
            for key in ("manual", "impact", "confirmed", "scoreEligible", "serve"):
                self.assertEqual(review(**{key: True})["side"], q["side"])
            for p in leg.values():
                p["height"] -= 0.6
            self.assertEqual(review(), q)

    def test_contradiction_or_late_range(self):
        s = 1
        q = call(s, "stranded_wide_sweep")
        leg = track(
            s, range(81, 91), lambda t: (0.6 - 10 * t, 1, 1.4 - t - 4.905 * t * t)
        )
        rays = [Bearing(3 + i / 30, -s, 10, 5) for i in range(5, 11)]
        self.assertEqual(_terminal_side(q, Clock(rays), {"a": leg}, []), q)
        contact = {"t": 3.1, "availableAt": 3.6, "surface": "floor"}
        self.assertEqual(_terminal_side(q, Clock(), {"a": leg}, [contact]), q)
        leg[90]["readyAt"] = 5.1
        leg[89]["readyAt"] = 5.1
        self.assertEqual(_terminal_side(q, Clock(), {"a": leg}, []), q)

    def test_wide_requires_incoming_and_follow_through(self):
        for s in (-1, 1):
            q = call(s, "low_after_return")

            def path(t, s=s):
                return abs(3.5 + 12 * t), s * (5 + 7 * t), 0.45 - 4 * t - 4.905 * t * t

            entry = track(-s, range(75, 80), path)
            end = track(s, range(88, 91), path)
            rays = [Bearing(3 + i / 30, s, s * 36, -4) for i in (7, 8)]
            tracks = {"a": entry, "b": end}
            self.assertEqual(
                _terminal_side(q, Clock(rays), tracks, [])["side"], winner(-s)
            )
            self.assertEqual(_terminal_side(q, Clock(), tracks, []), q)
            self.assertEqual(_terminal_side(q, Clock(rays), {"b": end}, []), q)
            entry[77]["height"] += 1
            self.assertEqual(_terminal_side(q, Clock(rays), tracks, []), q)

    def test_feed_counts_times_not_lenses(self):
        q = call(1, "deep_reception")
        leg = track(1, range(51, 91), lambda t: (6.8 + 3 * t, 1, 1))
        self.assertEqual(_slow_feed(q, {"a": leg}), "slow_deep_feed")
        half = dict(list(leg.items())[20:])
        self.assertIsNone(_slow_feed(q, {"a": half, "b": half}))
        fast = track(-1, range(48, 57), lambda t: (-5 - 8 * t, 0, 1))
        self.assertIsNone(_slow_feed(q, {"a": leg, "c": fast}))
        self.assertIsNone(_slow_feed(dict(q, confirmed=True), {"a": leg}))

    def test_service_reset_needs_observed_players_and_one_half(self):
        from .plai_metric_review import _possible_service_fault

        q = call(1, "stranded_wide_sweep")
        q["availableAt"] = 5.5
        rays = [Bearing(2.5 + i / 30, 1, 55, 10 - i) for i in range(16)]
        poses = []
        for i in range(-9, 12):
            t = 3 + i / 5
            deep = 8 if i < -3 else 5.5 if i < 5 else 6.4
            players = [
                {"xy": [2, 10 + d], "side": 1 if d > 0 else -1, "observed": True}
                for d in (3, deep, -8, -8)
            ]
            poses.append(
                {
                    "t": t,
                    "readyAt": t + 0.2,
                    "players": {"t": t, "readyAt": t + 0.2, "players": players},
                }
            )
        self.assertEqual(
            _possible_service_fault(q, Clock(rays), poses), "possible_service_fault"
        )
        self.assertIsNone(
            _possible_service_fault(q, Clock([*rays, Bearing(3.1, -1, 50, 5)]), poses)
        )
        for row in poses:
            if row["t"] > 4:
                row["players"]["players"][0]["observed"] = False
        self.assertIsNone(_possible_service_fault(q, Clock(rays), poses))
