"""Diagnostic-only reachability bounds on synthetic net-camera rays."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_ray_conflict import conflicts, review


def packet(t, d, *, mono=False):
    side = 1 if d > 0 else -1
    rays = []
    for i, offset in enumerate((-0.06, 0.06)):
        v = (d, -offset, 0.0)
        rays.append(
            {
                "observationId": f"{t}/{side}:{i}",
                "origin": [0.0, offset, 0.76],
                "camera": f"{side}:{i}",
                "side": side,
                "angularSigma": 0.003,
                "direction": [x / math.hypot(*v) for x in v],
                "readyAt": t + 0.2,
                "provenance": "input_ray",
            }
        )
        if mono:
            break
    return {"t": t, "readyAt": t + 0.2, "candidates": rays}


class ConflictChecks(unittest.TestCase):
    def test_forward_ray_not_infinite_line_and_prefix_immutable(self):
        for s in (-1, 1):
            prefix = [packet(1, s * 8), packet(1.1, -s * 4, mono=True)]
            result = list(conflicts(prefix))
            (e,) = result
            self.assertEqual(e["method"], "stereo_to_ray")
            self.assertAlmostEqual(e["distanceM"], math.hypot(8, 0.06))
            self.assertAlmostEqual(e["limitM"], 5.2)
            self.assertEqual(e["readyAt"], prefix[-1]["readyAt"])
            self.assertTrue(e["ambiguous"])
            self.assertFalse(e["scoreEligible"])
            self.assertNotIn("side", e)
            self.assertEqual(list(conflicts(prefix + [packet(1.2, s * 8)])), result)

    def test_jump_out_and_back_preserves_both_links(self):
        rows = [packet(1, 8), packet(1.04, 1), packet(1.1, 8.5)]
        a, b = conflicts(rows)
        self.assertAlmostEqual(a["distanceM"], 7)
        self.assertAlmostEqual(b["distanceM"], 7.5)
        self.assertEqual(a["method"], "stereo_to_stereo")
        self.assertEqual(a["toIds"], b["fromIds"])
        self.assertEqual(b["fromT"], a["t"])

    def test_no_alert_for_unanchored_ambiguous_stale_or_reachable_links(self):
        self.assertFalse(list(conflicts([packet(1, 8, mono=True), packet(1.05, -6)])))
        self.assertFalse(list(conflicts([packet(1, 8), packet(1.21, -6)])))
        self.assertFalse(list(conflicts([packet(1, 1), packet(1.05, -1)])))
        mixed = packet(1.05, 8, mono=True)
        mixed["candidates"] += packet(1.05, -8, mono=True)["candidates"]
        self.assertFalse(list(conflicts([packet(1, 8), mixed])))

    def test_reject_unreleased_rays_and_backward_clock(self):
        late = packet(1.05, 1)
        late["candidates"][0]["readyAt"] += 0.01
        for seq in ([packet(1, 8), late], [packet(1, 8), packet(0.95, 1)]):
            with self.assertRaises(ValueError):
                list(conflicts(seq))

    def test_stream_with_unrelated_player_fields(self):
        rows = [packet(2, -7), packet(2.04, -1)]
        with TemporaryDirectory() as work:
            path = Path(work) / "optical.jsonl"
            header = {"schema": "swoosh-rays-v1", "fps": 50}
            with path.open("w") as stream:
                for q in [header, *rows]:
                    print(json.dumps({**q, "players": {}}), file=stream)
            self.assertEqual(list(review(path)), list(conflicts(rows)))
