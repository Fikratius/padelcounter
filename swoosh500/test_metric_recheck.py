"""Replayed metric appeals in both court orientations."""

from unittest import TestCase

from .plai_metric_recheck import recheck
from .plai_rig_exchange import Bearing, winner


class Clock:
    def __init__(self, deadline=14):
        self.rows = [
            Bearing(i / 30, 1 if i < 155 else -1, 0, 10) for i in range(150, 160)
        ]
        self.ready = [deadline]

    def through(self, start, stop):
        return [r for r in self.rows if start <= r.t <= stop]

    def release(self, t):
        if t + 0.2 <= self.ready[-1]:
            return t + 0.2


def players(s, stamp):
    return {
        "t": stamp,
        "readyAt": stamp + 0.2,
        "players": {
            "t": stamp,
            "readyAt": stamp + 0.2,
            "players": [
                {"side": s, "observed": True, "xy": [x, 10 + 3 * s]} for x in (4, 7)
            ],
        },
    }


def ray(s, i, d, h):
    return {
        "t": i / 30,
        "readyAt": i / 30 + 0.3,
        "side": s,
        "depth": d,
        "height": h,
        "lateral": 0,
    }


def drive(s, first=240):
    return {
        i: ray(s, i, 2 + (i - first) * 0.5, 1.9 - (i - first) * 0.14)
        for i in range(first, first + 12)
    }


def outcome(s, tr, *, clock=None, poses=(), contacts=(), **extra):
    q = {
        "start": 4,
        "t": 10,
        "availableAt": 12,
        "side": winner(s),
        "half": s,
        "reason": "one_side_handling",
        "evidence": "low_after_return",
        "halves": 4,
        "scoreEligible": False,
        "confirmed": False,
        **extra,
    }
    return list(recheck(clock or Clock(), {"a": tr}, contacts, poses, [q], 3))


class Recheck(TestCase):
    def test_drive_then_blocked_reply(self):
        for s in (-1, 1):
            end = {
                i: ray(s, i, 1.1 + (300 - i) * 0.4, 0.51 + (300 - i) * 0.1)
                for i in range(294, 301)
            }
            tr = drive(s) | end
            (result,) = outcome(s, tr)
            self.assertEqual(result["evidence"], "low_reply_after_drive")
            self.assertEqual(result["side"], winner(s))
            self.assertFalse(result["scoreEligible"])
            self.assertAlmostEqual(result["availableAt"], 12.7)
            self.assertFalse(outcome(s, end))
            self.assertFalse(outcome(s, tr, clock=Clock(12.6)))
            self.assertFalse(outcome(s, tr, half=-s))
            self.assertFalse(outcome(s, tr, reason="service_setup"))
            for k in (
                "manual",
                "impact",
                "confirmed",
                "weakServe",
                "serve",
                "scoreEligible",
                "metricReason",
            ):
                self.assertFalse(outcome(s, tr, **{k: True}))
            tr[244]["readyAt"] = tr[245]["readyAt"] = 13
            self.assertFalse(outcome(s, tr))

    def test_deep_loss_continuation_and_late_detections(self):
        for s in (-1, 1):
            end = {i: ray(s, i, 9, 0.9) for i in range(294, 301)}
            tr = drive(s) | end
            clock = Clock()
            self.assertEqual(
                outcome(s, tr, clock=clock)[0]["evidence"], "deep_loss_after_drive"
            )
            clock.rows.append(Bearing(11, -s, 0, 25))
            self.assertFalse(outcome(s, tr, clock=clock))
            clock.rows[-1] = Bearing(12.8, -s, 0, 25)
            self.assertTrue(outcome(s, tr, clock=clock))

    def test_rebound_requires_both_defenders_out_of_reach(self):
        for s in (-1, 1):
            tr = {
                i: ray(s, i, 9, 0.04 + (0.1 if i < 294 else 0.03) * abs(294 - i))
                for i in range(290, 301)
            }
            poses = [players(s, i / 5) for i in range(48, 53)]
            options = {"reason": "rally_continues", "poses": poses}
            self.assertEqual(
                outcome(s, tr, **options)[0]["evidence"], "unreachable_floor"
            )
            clock = Clock()
            clock.rows.append(Bearing(10.3, s, 10, 10))
            self.assertFalse(outcome(s, tr, clock=clock, **options))
            clock.rows[-1] = Bearing(10.8, s, 0, 20)
            clock.rows.append(Bearing(10.9, s, 0, 25))
            self.assertFalse(outcome(s, tr, clock=clock, **options))
            poses[-1]["players"]["players"][0]["xy"] = [5, 10 + s * 8]
            self.assertFalse(outcome(s, tr, **options))
            for row in poses:
                row["players"]["players"][0]["observed"] = False
            self.assertFalse(outcome(s, tr, **options))

    def test_double_bounce_requires_fast_entry_and_two_net_players(self):
        for s in (-1, 1):
            leg = {
                i: ray(s, i, 3, 0.033 + 4.905 * (i / 30 - 9.5) * (10 - i / 30))
                for i in range(285, 301)
            }
            tr = drive(s, 225) | leg
            contacts = [
                {
                    "camera": "a",
                    "side": s,
                    "surface": "floor",
                    "t": t,
                    "availableAt": t + 0.5,
                }
                for t in (9.5, 10)
            ]
            poses = [players(-s, i / 5) for i in range(36, 40)]
            options = {
                "evidence": "angular_double_bounce",
                "firstTurn": 9.5,
                "contacts": contacts,
                "poses": poses,
            }
            self.assertEqual(
                outcome(s, tr, **options)[0]["evidence"], "drive_double_bounce"
            )
            self.assertFalse(outcome(s, leg, **options))
            poses[0]["readyAt"] = 13
            poses[1]["readyAt"] = 13
            self.assertFalse(outcome(s, tr, **options))
            poses[0]["readyAt"] = 8
            contacts[1]["availableAt"] = 13
            self.assertFalse(outcome(s, tr, **options))

    def test_metric_recheck_does_not_override_a_live_flight(self):
        from .plai_metric_review import review

        tr = drive(1) | {i: ray(1, i, 9, 0.9) for i in range(294, 301)}
        appeal = outcome(1, tr)
        tr.update({i: ray(-1, i, 1 + 0.5 * (i - 310), 2) for i in range(310, 320)})
        kept, rejected = review(Clock(), {"a": tr}, [], [], appeal)
        self.assertFalse(kept)
        self.assertEqual(rejected[0]["metricReason"], "metric_flight_continues")
