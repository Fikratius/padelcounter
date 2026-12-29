"""Mirrored analytical flights. A long lob is never a certified contact."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_high_return import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape
from .test_plai_wall_review import shot


def lob(side):
    return (
        [
            Bearing(1 + i * 0.06, side, 10, pitch, 2 + i, 1, z)
            for i, (pitch, z) in enumerate(
                ((10, 1.4), (4, 1), (0, 0.7), (-5, 0.3), (-2, 0.5), (0, 0.8))
            )
        ]
        + [
            Bearing(1.6 + i * 0.04, side, 8, 10 + 5 * i, 6 - 0.4 * i, 1, 2 + 0.3 * i)
            for i in range(6)
        ]
        + [
            Bearing(3.15 + i * 0.04, -side, 8, 35 - 3 * i, 4 + 0.2 * i, 1, 3 - 0.2 * i)
            for i in range(6)
        ]
    )


def project(rows, rays):
    with TemporaryDirectory() as directory:
        file = Path(directory) / "rays.jsonl"
        with file.open("w") as out:
            print("{}", file=out)
            for t, candidates in rays.items():
                print(json.dumps(dict(t=t, candidates=candidates)), file=out)
        return list(recover(tape(rows), file))


class HighReturnTest(unittest.TestCase):
    def test_receiver_on_both_halves(self):
        for s, side in ((1, "near"), (-1, "far")):
            rows = lob(s)
            (call,) = recover(tape(rows), None)
            self.assertEqual(call["side"], side)
            self.assertFalse(call["confirmed"] or call["scoreEligible"])
            self.assertNotIn("wallHeightM", call)
            self.assertGreaterEqual(call["availableAt"] - call["t"], 2.5)
            self.assertFalse(list(recover(tape(rows, 5.3), None)))

    def test_bounce_and_stereo_required(self):
        rows = lob(1)
        for trial in (
            rows[6:],
            [replace(r, depth=0) for r in rows],
            [replace(r, pitch=max(0, r.pitch)) for r in rows],
        ):
            self.assertFalse(list(recover(tape(trial), None)))

    def test_renewed_play_veto_is_bounded(self):
        rows = lob(1)
        reply = [Bearing(4.4 + 0.04 * i, 1, 0, 8) for i in range(5)]
        self.assertFalse(list(recover(tape(rows + reply), None)))
        late = [replace(r, t=r.t + 2) for r in reply]
        self.assertEqual(
            list(recover(tape(rows + late), None)), list(recover(tape(rows), None))
        )

    def test_projected_glass_height(self):
        for s, side in ((1, "far"), (-1, "near")):
            rows, rays, _ = shot(s, False, height=2.3)
            (call,) = project(rows, rays)
            self.assertEqual(call["side"], side)
            self.assertAlmostEqual(call["wallHeightM"], 0.69, delta=0.06)
            self.assertFalse(call["confirmed"] or call["scoreEligible"])
            self.assertFalse(project(rows + [Bearing(2.6, -s, 0, 3)], rays))

    def test_floor_first_or_insufficient_observations(self):
        rows, rays, _ = shot(1, False, height=1.15)
        self.assertFalse(project(rows, rays))
        rows, rays, _ = shot(1, False, height=2.3)
        self.assertFalse(project(rows[7:], rays))
