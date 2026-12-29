"""Synthetic bearings, synchronized observations and delayed reply checks."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_near_stop import filter_replies, recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def build(side, deep):
    if deep:
        a = [Bearing(1 + i * 0.05, -side, 35 + 10 * i, 25) for i in range(4)]
        b = [Bearing(1.3 + i * 0.05, side, 70 - 4 * i, 15 - 3 * i) for i in range(8)]
        b.extend(
            Bearing(
                1.7 + i * 0.05,
                side,
                38 - 3 * i,
                -4 + i,
                6 + 0.65 * i,
                3.5,
                0.3 + 0.04 * i,
            )
            for i in range(5)
        )
        rows = a + b
        observations = [(t, side, [(-2, 5), (1, 5)]) for t in (1.7, 1.9)]
    else:
        a = [
            Bearing(
                1 + i * 0.07,
                -side,
                -10 + 2 * i,
                2 + i,
                5 - i,
                -1 + 0.2 * i,
                0.75 + 0.1 * i,
            )
            for i in range(5)
        ]
        b = [
            Bearing(
                1.4 + i * 0.06,
                side,
                15,
                -i,
                1.5 + 0.7 * i,
                0.5 + 0.2 * i,
                0.95 - 0.17 * i,
            )
            for i in range(5)
        ]
        c = [Bearing(2.1 + i * 0.05, side, 53 + 4 * i, 25 - 3 * i) for i in range(3)]
        rows = a + b + c
        observations = [(1, -side, [(-1, 5)]), (1.6, side, [(1.2, 5)])]
    for t in (3.2, 4.3):
        rows.extend(
            Bearing(t + i * 0.05, -side, 1 + i, 3, 7, 0.2, 0.8) for i in range(3)
        )
        observations.append((t, -side, [(0, 7)]))
    return rows, observations


def results(rows, observations, through=8, delay=0, observed=True):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "optical.jsonl"
        with path.open("w") as f:
            print("{}", file=f)
            for t, side, xy in observations:
                if t > through:
                    break
                players = [
                    {"xy": [5 + x, 10 + side * d], "observed": observed, "side": side}
                    for x, d in xy
                ]
                packet = {"t": t, "readyAt": t + 0.2 + delay, "players": players}
                print(
                    json.dumps({"t": t, "readyAt": t + 0.2, "players": packet}), file=f
                )
        return list(recover(tape([p for p in rows if p.t <= through], through), path))


class ResetTests(unittest.TestCase):
    def test_both_directions_and_deadlines(self):
        for deep in (True, False):
            for side in (1, -1):
                rows, obs = build(side, deep)
                (call,) = results(rows, obs)
                self.assertEqual(call["side"], "near" if side == 1 else "far")
                self.assertFalse(call["confirmed"] or call["scoreEligible"])
                self.assertAlmostEqual(call["availableAt"], call["t"] + 3.2)
                self.assertEqual(results(rows, obs, through=call["t"] + 3), [call])
                self.assertFalse(results(rows, obs, through=call["t"] + 2.95))
                later = rows + [Bearing(6, side, 22, 13)]
                self.assertEqual(results(later, obs), [call])

    def test_no_inference_from_silence_or_late_observations(self):
        for deep in (True, False):
            rows, obs = build(1, deep)
            self.assertFalse(results(rows[:-3], obs))
            self.assertFalse(results(rows, obs, delay=1.5))
            self.assertFalse(results(rows, obs, observed=False))
            self.assertFalse(results(rows + [Bearing(3.8, 1, 22, 13)], obs))
            self.assertFalse(results(rows, [*obs[:-1], (4.3, -1, [(3, 6)])]))

    def test_do_not_mistake_a_possible_save_for_a_winner(self):
        rows, obs = build(-1, True)
        obs[1] = (1.9, -1, [(-2, 6), (3, 8)])
        self.assertFalse(results(rows, obs))
        rows, obs = build(-1, False)
        rows[11] = replace(rows[11], pitch=30)
        self.assertFalse(results(rows, obs))

    def test_discontinuous_feed_must_be_slow(self):
        rows, obs = build(1, True)
        jump = [Bearing(2.3, 1, 10, -2), Bearing(2.333, 1, 52, 12)]
        feed = [
            Bearing(2.6 + i * 0.05, -1, 2, 8, 1 + i * 0.3, 0.1, 1) for i in range(5)
        ]
        self.assertEqual(results(rows + jump + feed, obs), results(rows, obs))
        self.assertFalse(results(rows + jump[:1] + feed, obs))
        self.assertFalse(
            results(rows + jump + feed[:-1] + [replace(feed[-1], depth=4)], obs)
        )


class ReplyTests(unittest.TestCase):
    def setUp(self):
        self.arrival = [
            Bearing(1.8 + i * 0.1, 1, 12, 20, 2 + 0.5 * i, 1, 2 - 0.25 * i)
            for i in range(3)
        ]
        self.event = {"t": 2, "availableAt": 4.2, "evidence": "quiet_after_exchange"}
        self.response = [
            Bearing(5 + i * 0.07, 1, 12, 25 - i * 5, 1 + i * 0.6, 1, 2.5 - 0.4 * i)
            for i in range(5)
        ]

    def test_wait_selected_before_the_next_flight(self):
        calls, removed = filter_replies(tape(self.arrival, through=4), [self.event], [])
        self.assertFalse(calls)
        self.assertEqual(removed[0]["check"], "incomplete_reply_window")
        calls, removed = filter_replies(tape(self.arrival), [self.event], [])
        self.assertFalse(removed)
        self.assertEqual(calls[0]["availableAt"], 6.2)
        calls, removed = filter_replies(
            tape(self.arrival + self.response), [self.event], []
        )
        self.assertFalse(calls)
        self.assertEqual(removed[0]["availableAt"], 6.2)
        self.assertEqual(removed[0]["check"], "airborne_arrival")

    def test_never_retract_an_earlier_release_or_confirmed_call(self):
        for at in (5, 6.2):
            released = {"t": 3, "availableAt": at, "evidence": "ground"}
            calls, removed = filter_replies(
                tape(self.arrival), [self.event, released], []
            )
            self.assertEqual(calls, [released])
            self.assertEqual(removed[0]["reason"], "same_exchange")
        confirmed = dict(self.event, confirmed=True)
        calls, removed = filter_replies(
            tape(self.arrival + self.response), [confirmed], []
        )
        self.assertEqual(calls, [confirmed])
        self.assertFalse(removed)

    def test_first_turn_with_live_return(self):
        e = dict(self.event, evidence="angular_floor_tail", early=True, monoTarget=True)
        rows = [
            Bearing(1.8, 1, 20, 13, 6, 1, 2.2),
            Bearing(2, 1, 16, -6),
            Bearing(2.1, 1, 13, -5, 8, 1, 0.2),
            Bearing(2.2, 1, 12, -3, 8.5, 1, 0.5),
        ]
        reply = [
            Bearing(4.5, -1, 22, 2),
            Bearing(4.7, -1, 19, -10),
            Bearing(5, -1, 13, 7, 5, 1, 1),
            Bearing(5.06, -1, 7, 12, 4, 1, 1.7),
        ]
        calls, removed = filter_replies(tape(rows + reply), [e], [])
        self.assertFalse(calls)
        self.assertEqual(removed[0]["check"], "deep_first_turn")
        self.assertTrue(filter_replies(tape(rows + reply[:-1]), [e], [])[0])
