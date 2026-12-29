"""End-of-flight hypotheses from synthetic bearings only."""

import unittest
from dataclasses import replace

from .plai_quiet_tail import WAIT, recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def motion(kind, side=1, mirror=1, fps=30):
    def arc(start, half, az, pitch, depth):
        steps = fps // 5

        def lerp(a, b, f):
            return a + (b - a) * f

        def point(i):
            f = i / steps
            angle = (
                lerp(*pitch, f)
                if len(pitch) == 2
                else (
                    lerp(*pitch[:2], f * 2) if f <= 0.5 else lerp(*pitch[1:], f * 2 - 1)
                )
            )
            return Bearing(
                start + i / fps, half, mirror * lerp(*az, f), angle, lerp(*depth, f)
            )

        return [point(i) for i in range(steps + 1)]

    if kind in ("low_drop", "rebound"):
        lead = arc(0.1, -side, (14, 8), (4, 20), (4, 2)) + arc(
            1, side, (8, 14), (22, 8), (2, 5)
        )
        return lead + arc(
            1.65,
            side,
            (14, 20),
            (11, -8) if kind == "low_drop" else (25, -3, 21),
            (3, 7),
        )
    previous, tail = {
        "descent": (((10, 25), (12, -8), (4, 3)), ((25, 13), (26, 3), (1, 4))),
        "drive": (((10, 25), (14, 37), (4, 1.2)), ((40, 24), (26, 3), (3, 8))),
        "skid": (((10, 25), (2, 10), (4, 2)), ((50, 35), (-3, -9), (3, 8))),
        "lift": (((60, 70), (28, 6), (3, 2)), ((10, 5), (18, 40), (3, 2))),
    }[kind]
    return arc(1, -side, *previous) + arc(1.5, side, *tail)


class QuietTailTests(unittest.TestCase):
    def test_mirrored_and_resampled(self):
        for kind in ("low_drop", "rebound", "descent", "drive", "skid", "lift"):
            for half, mirror, fps in ((1, 1, 30), (-1, -1, 50)):
                with self.subTest(kind=kind, half=half):
                    rows = motion(kind, half, mirror, fps)
                    capture = tape(rows)
                    capture.times = [i / fps for i in range(9 * fps + 1)]
                    capture.ready = [t + 0.2 for t in capture.times]
                    (call,) = recover(capture)
                    self.assertEqual(call["evidence"], "unanswered_" + kind)
                    self.assertEqual(call["t"], rows[-1].t)
                    self.assertEqual(call["side"], "near" if half == 1 else "far")
                    self.assertGreaterEqual(call["availableAt"], call["t"] + WAIT)
                    self.assertFalse(call["scoreEligible"] or call["confirmed"])

    def test_truncation_or_reply_cannot_be_scored(self):
        rows = motion("drive")
        self.assertFalse(list(recover(tape(rows, through=3.5))))
        extra = Bearing(rows[-1].t + 1, -1, 5, 7)
        self.assertFalse(list(recover(tape(rows + [extra]))))
        self.assertEqual(
            list(recover(tape(rows + [replace(extra, t=extra.t + WAIT)]))),
            list(recover(tape(rows))),
        )

    def test_reject_spare_ball_and_single_half_practice(self):
        rows = motion("low_drop")
        self.assertFalse(list(recover(tape([r for r in rows if r.side == 1]))))
        rows[-2] = replace(rows[-2], az=-50)
        self.assertFalse(list(recover(tape(rows))))

    def test_no_depth_is_no_stereo_support(self):
        for kind in ("drive", "descent", "rebound", "lift", "skid"):
            rows = [replace(r, depth=float("nan")) for r in motion(kind)]
            self.assertFalse(list(recover(tape(rows))), kind)
