"""Transient endings must have measured support, a quiet tail and a clock."""

from types import SimpleNamespace
from unittest import TestCase

from . import plai_terminal as terminal


class Clock:
    def __init__(self, runs, end=12):
        self.end = end
        self.rows = [
            SimpleNamespace(t=i / 30, side=side, pitch=8)
            for side, leg in runs.items()
            for i in leg
        ]
        self.rows.sort(key=lambda q: q.t)

    def through(self, start, end):
        return [r for r in self.rows if start <= r.t <= end]

    def release(self, t):
        if t + 0.2 <= self.end:
            return t + 0.2


def leg(first, side, positions):
    return {
        i: {
            "t": i / 30,
            "readyAt": i / 30 + 0.30,
            "side": side,
            "depth": x,
            "lateral": 0,
            "height": z,
        }
        for i, (x, z) in enumerate(positions, first)
    }


def run(tracks, contacts=(), end=12, latch=1):
    return list(terminal.end_proposals(Clock(tracks, end), tracks, contacts, latch))


class TestTerminal(TestCase):
    def test_low_brake_requires_span_and_no_reply(self):
        for s in (-1, 1):
            contact = {
                "t": 4.0,
                "availableAt": 4.5,
                "side": s,
                "surface": "possible_stroke",
                "position": (s, 0, 1.15),
                "before": (-9 * s, 0, -1),
                "after": (2 * s, 0, -1),
            }
            prior = leg(60, -s, [(4, 1.3)] * 10)
            before = leg(100, s, [(7 - 0.30 * i, 1.2) for i in range(18)])
            later = leg(128, s, [(1 + 0.08 * i, 0.80 - 0.06 * i) for i in range(8)])
            tracks = {-s: prior, s: before | later}
            calls = run(tracks, [contact])
            self.assertEqual(len(calls), 1)
            q = calls[0]
            self.assertEqual(q["evidence"], "low_blocked_return")
            self.assertEqual(q["side"], "near" if s > 0 else "far")
            self.assertFalse(q["scoreEligible"])
            self.assertFalse(q["confirmed"])
            self.assertNotIn("metricContact", q)
            self.assertEqual(run(tracks, [contact], end=7.39), [])
            self.assertEqual(run(tracks, [contact], latch=7.5), [])
            self.assertEqual(run(tracks, [dict(contact, availableAt=8)]), [])
            self.assertEqual(run(tracks, [dict(contact, after=(8 * s, 0, -1))]), [])
            self.assertEqual(run({-s: prior, s: before}, [contact]), [])
            tracks[-s].update(leg(159, -s, [(3, 1.5)] * 5))
            self.assertEqual(run(tracks, [contact]), [])

    def test_glass_requires_reversal_and_no_prior_floor(self):
        for s in (-1, 1):
            prior = leg(85, -s, [(4, 2)] * 8)
            before = leg(112, s, [(6.5 + 0.45 * i, 3 - 0.2 * i) for i in range(8)])
            after = leg(126, s, [(9 - 0.19 * i, 1.2) for i in range(8)])
            tracks = {-s: prior, s: before | after}
            calls = run(tracks)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["evidence"], "deep_no_reply")
            self.assertEqual(calls[0]["side"], "far" if s > 0 else "near")
            self.assertEqual(run({-s: prior, s: before}), [])
            floor = {"t": 3.12, "availableAt": 3.8, "side": s, "surface": "floor"}
            self.assertEqual(run(tracks, [floor]), [])
            self.assertEqual(run(tracks, [dict(floor, availableAt=8)]), calls)
            # Later packets cannot change a released decision.
            tracks[-s].update(leg(230, -s, [(2, 2)] * 6))
            self.assertEqual(run(tracks), calls)

    def test_drive_needs_reply_history_and_matching_velocity(self):
        prior = leg(57, 1, [(3, 2)] * 7)
        approach = leg(100, -1, [(4 - 0.6 * i, 1.65 - 0.02 * i) for i in range(6)])
        receive = leg(109, 1, [(1.4 + 0.6 * i, 1.4 - 0.06 * i) for i in range(5)])
        tracks = {-1: approach, 1: prior | receive}
        calls = run(tracks)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["evidence"], "unanswered_crossing")
        self.assertEqual(calls[0]["side"], "near")
        self.assertEqual(run({-1: approach, 1: receive}), [])
        self.assertEqual(
            run(
                {
                    -1: approach,
                    1: prior | leg(109, 1, [(1.4 - 0.2 * i, 1.4) for i in range(5)]),
                }
            ),
            [],
        )
        self.assertEqual(
            run(
                {
                    -1: approach,
                    1: prior | {i: dict(p, lateral=3) for i, p in receive.items()},
                }
            ),
            [],
        )
        tracks[-1].update(leg(125, -1, [(4, 2)] * 6))
        self.assertEqual(run(tracks), [])

    def test_conflicting_lenses_split_a_leg(self):
        a = leg(10, 1, [(5, 1.3)] * 7)
        b = leg(13, 1, [(8, 1.3)])
        self.assertEqual([len(g) for g in terminal._legs({"a": a, "b": b})], [3, 3])
        b = leg(13, 1, [(5.1, 1.3)])
        merged = list(terminal._legs({"a": a, "b": b}))
        self.assertAlmostEqual(merged[0][3]["depth"], 5.05)
        self.assertEqual(a[13]["depth"], 5)
