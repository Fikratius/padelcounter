"""Controlled angular arcs for both pairs of cameras and acquisition rates."""

import unittest
from dataclasses import replace

from .plai_post_rebound import WAIT, recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def arc(t, az, step, pitches, fps=30, side=1):
    return [
        Bearing(t + i / fps, side, az + i * step, pitch)
        for i, pitch in enumerate(pitches)
    ]


class PostReboundTests(unittest.TestCase):
    def setUp(self):
        self.play = arc(0, 20, 2, range(22, 5, -1), side=-1)
        self.drop = arc(1, 45, 1, [6, 4, 1, -2, -6, -8, -11])
        self.repeat = arc(1.7, 54, 0.3, [3, 1, -2, -5, -8, -11, -15, -19])
        self.outward = arc(1, 25, 5, [4, 6, 8, 11, 13, 13, 11])
        self.reverse = arc(1.5, 67, -1, [-6, -5, -3, -2, -1, -1, 0, 0])
        self.crest = arc(1, 59, 2.5, [8, 9, 12, 14, 15, 12, 8, 4, 1])

    def test_mirror_and_exposure_deadline(self):
        for tail, kind in (
            (self.drop + self.repeat, "low_rebound_drop"),
            (self.outward + self.reverse, "low_post_reversal"),
            (self.crest, "post_crest"),
        ):
            for half in (-1, 1):
                for sign in (-1, 1):
                    rows = [
                        replace(q, side=half * q.side, az=sign * q.az)
                        for q in self.play + tail
                    ]
                    last = rows[-1]
                    [call] = recover(tape(rows))
                    self.assertEqual(call["evidence"], kind)
                    self.assertEqual(call["side"], "near" if half == 1 else "far")
                    self.assertFalse(call["confirmed"] or call["scoreEligible"])
                    self.assertGreaterEqual(call["availableAt"], last.t + WAIT)
                    self.assertFalse(
                        list(recover(tape(rows, through=last.t + WAIT - 0.1)))
                    )
                    for side in (-1, 1):
                        self.assertFalse(
                            list(
                                recover(
                                    tape(rows + [Bearing(last.t + 1, side, 20, 12)])
                                )
                            )
                        )
                    self.assertEqual(
                        [call],
                        list(
                            recover(
                                tape(
                                    rows + [Bearing(last.t + WAIT + 0.2, half, 20, 20)]
                                )
                            )
                        ),
                    )

    def test_50_hz_track(self):
        rows = self.play + arc(1, 59, 2.5, [8, 9, 12, 14, 15, 12, 8, 4, 1], fps=50)
        observed = tape(rows)
        observed.times = [i / 50 for i in range(451)]
        observed.ready = [t + 0.1 for t in observed.times]
        [call] = recover(observed)
        self.assertEqual(call["evidence"], "post_crest")
        self.assertAlmostEqual(call["availableAt"], rows[-1].t + WAIT + 0.1)

    def test_breaks_in_identity_or_missing_turn(self):
        for tail in (
            self.repeat,
            self.drop + [Bearing(1.5, -1, 53, 0)] + self.repeat,
            self.drop + [replace(q, az=-q.az) for q in self.repeat],
            self.drop + [replace(q, pitch=-15 - i) for i, q in enumerate(self.repeat)],
            self.outward + [replace(q, az=67 + i) for i, q in enumerate(self.reverse)],
            [replace(q, pitch=17 - 2 * i) for i, q in enumerate(self.crest)],
            self.crest[:3] + [replace(self.crest[-1], t=1.45)],
        ):
            self.assertFalse(list(recover(tape(self.play + tail))))
        self.assertFalse(list(recover(tape(self.crest))))
        self.assertFalse(
            list(recover(tape([replace(q, side=1) for q in self.play + self.crest])))
        )
