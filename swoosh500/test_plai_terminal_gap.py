"""Frame-rate, symmetry and release-clock checks on synthetic bearings."""

import unittest
from dataclasses import replace
from math import atan, degrees

from .plai_rig_exchange import Bearing, Tape, winner
from .plai_terminal_gap import recover


def journal(rows, fps=30, seconds=10):
    tape = Tape.__new__(Tape)
    tape.rows = rows
    tape.stamps = [p.t for p in rows]
    tape.times = [i / fps for i in range(fps * seconds + 1)]
    tape.ready = [t + 0.2 for t in tape.times]
    return tape


def history(side=1, fps=30):
    # Observed activity on both halves including a final ascending lift.
    prior = [Bearing(1 + i / fps, side, -10, 0, 3, -0.5, 0.8) for i in range(5)]
    through = [
        Bearing(2 + i / fps, -side, 7, 18 - 2 * i, 4, 0.5, 2 - i * 0.1)
        for i in range(10)
    ]
    lift = [Bearing(3 + i / fps, side, -20, 10 + 5 * i) for i in range(6)]
    return prior + through + lift


def exit_arc(side=1, sign=1, fps=30):
    # Constant lateral offset and uniform approach to the plane at t=4.8.
    return [
        Bearing(
            4 + i / fps,
            side,
            sign * degrees(atan(1 / (0.8 - i / fps))),
            12 + 40 * i / fps,
        )
        for i in range(int(0.4 * fps) + 1)
    ]


def drop(side=1, sign=1, fps=30):
    ticks = int(0.4 * fps)
    approach = [
        Bearing(4 + i / fps, side, sign * (30 + 35 * i / ticks), 35 - 50 * i / ticks)
        for i in range(ticks + 1)
    ]
    rebound = [
        Bearing(
            4 + (ticks + i) / fps,
            side,
            sign * (65 - 15 * i / ticks),
            -15 + 30 * i / ticks,
        )
        for i in range(1, ticks + 1)
    ]
    return approach + rebound


def blocked(side=1, sign=1, fps=30):
    stereo = [
        Bearing(4 + i / fps, side, sign * (12 - 4 * i), 25 - 8 * i, 1, 0, 1.3 - i * 0.1)
        for i in range(3)
    ]
    sweep = [
        Bearing(4 + 0.2 + i / fps, side, -sign * (30 + 5 * i), 12 - 2.5 * i)
        for i in range(7)
    ]
    rest = [
        Bearing(4 + 0.6 + i / fps, side, -sign * 50, 1) for i in range(int(0.8 * fps))
    ]
    return stereo + sweep + rest


class TerminalGapTests(unittest.TestCase):
    def test_halves_and_wings_at_both_rates(self):
        for fps in (30, 50):
            for side in (-1, 1):
                for sign in (-1, 1):
                    for make, label in (
                        (drop, "own_half_lift"),
                        (blocked, "stalled_near_net"),
                        (exit_arc, "wide_fade"),
                    ):
                        tail = make(side, sign, fps)
                        rows = history(side, fps) + tail
                        (event,) = recover(journal(rows, fps))
                        self.assertEqual(event["evidence"], label)
                        self.assertEqual(event["side"], winner(side))
                        self.assertFalse(event["confirmed"] or event["scoreEligible"])
                        self.assertEqual(event["lastSeen"], tail[-1].t)
                        self.assertGreater(event["availableAt"], tail[-1].t)
                        if make is exit_arc:
                            self.assertAlmostEqual(event["t"], 4.8)
                        else:
                            self.assertEqual(
                                event["t"], min(tail, key=lambda p: p.pitch).t
                            )

    def test_short_prefix_cannot_produce_a_final_call_or_peek_into_future(self):
        for make in (drop, blocked, exit_arc):
            rows = history() + make()
            tape = journal(rows)
            (call,) = recover(tape)
            i = tape.ready.index(call["availableAt"])
            tape.times = tape.times[:i]
            tape.ready = tape.ready[:i]
            self.assertEqual(recover(tape), [])
            later = Bearing(call["availableAt"] + 0.3, -1, 35, 23)
            self.assertEqual(recover(journal(rows + [later])), [call])

    def test_reply_veto_even_if_only_a_single_stereo_measurement(self):
        for make in (drop, blocked, exit_arc):
            rows = history() + make()
            t = rows[-1].t + 0.5
            for reply in (
                [Bearing(t, -1, 15, 20)],
                [Bearing(t, -1, 12, -2, 4, 0, 0.6)],
                [Bearing(t + i / 30, -1, 15, 4) for i in range(4)],
            ):
                self.assertEqual(recover(journal(rows + reply)), [])

    def test_own_half_needs_real_launch_and_reversal(self):
        precursor = history()
        self.assertEqual(recover(journal(precursor[:-6] + drop())), [])
        self.assertEqual(
            recover(
                journal(precursor + [replace(p, pitch=max(p.pitch, 0)) for p in drop()])
            ),
            [],
        )
        arc = drop()
        arc[-3] = replace(arc[-3], pitch=-6)
        self.assertEqual(recover(journal(precursor + arc)), [])

    def test_no_stereo_no_settled_net_and_no_static_background_exchange(self):
        arc = blocked()
        unsupported = [Bearing(q.t, q.side, q.az, q.pitch) for q in arc]
        self.assertEqual(recover(journal(history() + unsupported)), [])
        moving = [
            replace(q, az=q.az + 20 * (q.t - 4.6)) if q.t > 4.6 else q for q in arc
        ]
        self.assertEqual(recover(journal(history() + moving)), [])
        static = [replace(q, pitch=0) for q in history()]
        for make in (drop, blocked, exit_arc):
            self.assertEqual(recover(journal(static + make())), [])
            self.assertEqual(recover(journal(make())), [])

    def test_wide_exit_requires_consistent_rate_and_no_angular_teleport(self):
        arc = exit_arc()
        stale = replace(arc[-1], t=arc[-1].t + 0.3)
        (call,) = recover(journal(history() + arc + [stale]))
        self.assertAlmostEqual(call["t"], 4.8)
        self.assertEqual(
            recover(journal(history() + arc + [replace(stale, az=-67)])), []
        )
        self.assertEqual(
            recover(journal(history() + [replace(q, az=66) for q in arc])), []
        )
        drive = [
            replace(q, az=degrees(atan(1 / (1.1 - 3 * i / 30))))
            for i, q in enumerate(arc[:10])
        ]
        self.assertEqual(recover(journal(history() + drive)), [])
