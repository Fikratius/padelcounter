"""The delayed scale check stays on one lens and supports only measured ticks."""

import unittest
from math import dist
from unittest.mock import patch

from .plai_lens_depth import WAIT, LensDepth
from .test_plai_causal_depth import packet


def run(frames, camera="1:0", *, motion=True):
    tracker = LensDepth(camera, motion=motion)
    return [p for frame in frames for p in tracker.push(frame)]


class ConsensusTest(unittest.TestCase):
    def test_analytic_early_positions_from_one_lens(self):
        for side in (-1, 1):
            pairs = [packet(i, 30, side, pair=True)[0] for i in range(33)]
            for lens in (0, 1):
                camera = f"{side}:{lens}"
                solo = [dict(f, candidates=[f["candidates"][lens]]) for f in pairs]
                estimates = run(solo, camera)
                self.assertEqual(run(pairs, camera), estimates)
                recovered = [e for e in estimates if e["method"] == "gravity_consensus"]
                self.assertTrue(recovered)
                for e in recovered:
                    i = round(e["t"] * 30)
                    x, y, z = packet(i, 30, side)[1]
                    origin = solo[i]["candidates"][0]["origin"]
                    self.assertAlmostEqual(
                        e["distanceM"], dist(origin, (side * x, y, z)), places=5
                    )
                    self.assertAlmostEqual(e["depth"], x, places=5)
                    self.assertFalse(e["scoreEligible"] or e["observed"])
                    self.assertGreaterEqual(e["fitCount"], 3)
                    self.assertLess(e["rangeSpread"], 1e-5)
                    self.assertNotIn(e["observationId"], e["supportIds"])
                    self.assertEqual(len(e["supportIds"]), len(set(e["supportIds"])))
                    for key in e["supportIds"]:
                        frame, sensor = map(int, key.split("/"))
                        self.assertEqual(sensor, lens)
                        self.assertLessEqual(solo[frame]["readyAt"], e["readyAt"])

    def test_no_backdating_or_interpolation_into_gaps(self):
        frames = [packet(i, 30)[0] for i in range(33)]
        frames[4]["candidates"] = []
        estimates = run(frames)
        self.assertTrue(any(e["method"] == "gravity_consensus" for e in estimates))
        self.assertTrue(all(e["observationId"] != "4/0" for e in estimates))
        self.assertTrue(all(e["readyAt"] >= e["t"] + WAIT for e in estimates))
        for stop in (10, 13, 16, 22, 29):
            cutoff = frames[stop]["readyAt"]
            self.assertEqual(
                run(frames[: stop + 1]),
                [e for e in estimates if e["readyAt"] <= cutoff],
            )

    def test_fills_only_previous_abstentions(self):
        frames = [packet(i, 30)[0] for i in range(33)]
        estimates = run(frames)
        with patch("swoosh500.plai_lens_depth.add_votes"):
            prior = run(frames)
        self.assertEqual(
            [e for e in estimates if e["method"] != "gravity_consensus"], prior
        )
        self.assertEqual(len(estimates), len({e["t"] for e in estimates}))
        self.assertFalse(
            any(e["method"] == "gravity_consensus" for e in run(frames, motion=False))
        )
