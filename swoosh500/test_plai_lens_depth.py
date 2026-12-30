"""The lens estimator must not rely on the camera hidden for validation."""

import unittest
from math import dist
from unittest.mock import patch

from .plai_lens_depth import WAIT, LensDepth
from .test_plai_causal_depth import packet
from .test_plai_floor_range import flight


def ranges(stream, camera="1:0"):
    model = LensDepth(camera)
    return [p for q in stream for p in model.push(q)]


class LensTest(unittest.TestCase):
    def test_other_camera_and_people_have_no_effect(self):
        for side in (-1, 1):
            full = [packet(i, 30, side=side, pair=True)[0] for i in range(33)]
            for lens in range(2):
                c = f"{side}:{lens}"
                solo = [dict(q, candidates=[q["candidates"][lens]]) for q in full]
                predicted = ranges(solo, c)
                self.assertTrue(predicted)
                self.assertEqual(
                    predicted, ranges([dict(f, players={"bad": True}) for f in full], c)
                )
                for e in predicted:
                    self.assertFalse(e["scoreEligible"] or e["observed"])
                    self.assertTrue(
                        all(k.endswith(f"/{lens}") for k in e["supportIds"])
                    )
                    if e["method"] == "gravity_only":
                        i = round(30 * e["t"])
                        (x, y, z) = packet(i, 30, side=side)[1]
                        origin = solo[i]["candidates"][0]["origin"]
                        self.assertAlmostEqual(
                            e["distanceM"], dist(origin, (x * side, y, z)), places=5
                        )
                        self.assertAlmostEqual(e["depth"], x, places=5)

    def test_prior_and_floor_do_not_need_the_end_of_a_recording(self):
        frames = [q for q, _ in flight()]
        output = ranges(frames)
        self.assertTrue(
            {"floor_arc", "lens_motion"} <= set(e["method"] for e in output)
        )
        self.assertEqual(len(output), len({e["t"] for e in output}))
        for i in (5, 12, 20, 28):
            cutoff = frames[i]["readyAt"]
            self.assertEqual(
                ranges(frames[: i + 1]), [p for p in output if p["readyAt"] <= cutoff]
            )
        self.assertTrue(all(e["readyAt"] >= e["t"] + WAIT for e in output))

    def test_gaps_do_not_create_estimates_or_cross_an_unseen_turn(self):
        rows = [q for q, _ in flight()]
        for i, q in enumerate(rows):
            if i in range(3, 14):
                q["candidates"] = []
        for p in ranges(rows):
            self.assertGreaterEqual(p["t"], 14 / 30)
            self.assertTrue(all(int(k.split("/")[0]) >= 14 for k in p["supportIds"]))

    def test_physics_wins_over_a_conflicting_prior(self):
        rows = [packet(i, 30)[0] for i in range(34)]
        expected = [p for p in ranges(rows) if p["method"] == "gravity_only"]
        self.assertTrue(expected)
        with patch(
            "swoosh500.plai_lens_depth.models", return_value=([1.0, []], [0.01, []])
        ):
            noisy = ranges(rows)
        self.assertEqual([p for p in noisy if p["method"] == "gravity_only"], expected)

    def test_bad_clock_or_lens(self):
        with self.assertRaises(ValueError):
            LensDepth("fifth")
        f = packet(0, 30)[0]
        with self.assertRaises(ValueError):
            ranges([f, f])
        with self.assertRaises(ValueError):
            ranges([dict(f, readyAt=0.9)])
