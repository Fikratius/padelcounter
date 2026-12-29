"""Analytic flights for the temporal range estimator."""

import unittest
from math import expm1, hypot

from .plai_causal_depth import CausalDepth


def packet(i, fps, side=1, pair=False, cross=False):
    t = i / fps
    dt = t - 0.4 if cross else t
    travel = -expm1(-0.22 * dt) / 0.22
    x = (0 if cross else 3) + 8 * travel
    y = 0.4 + 3 * travel
    z = 2 + 1.3 * travel - 9.81 * (dt - travel) / 0.22
    x *= side
    s = -1 if x < 0 else 1
    rays = []
    for k in range(2 if pair else 1):
        origin = (0.075 if s > 0 else 0.015, 0.06 if k else -0.06, 0.76)
        a = (x - origin[0], y - origin[1], z - origin[2])
        rays.append(
            {
                "origin": origin,
                "direction": [v / hypot(*a) for v in a],
                "provenance": "input_ray",
                "observationId": f"{i}/{k}",
                "camera": f"{s}:{k}",
                "angularSigma": 0.001,
                "readyAt": t + 0.2,
                "side": s,
            }
        )
    return {"candidates": rays, "t": t, "readyAt": t + 0.2}, (abs(x), y, z)


class RangeTest(unittest.TestCase):
    def test_single_lens_ballistic_scale_and_stereo_history(self):
        for fps in (30, 50):
            for side in (-1, 1):
                for method in ("gravity_only", "stereo_history"):
                    tracker = CausalDepth()
                    for i in range(fps // 2 + 1):
                        row, xyz = packet(
                            i,
                            fps,
                            side,
                            pair=method == "stereo_history" and i < fps // 2,
                        )
                        result = tracker.push(row)
                        if len(row["candidates"]) == 2:
                            self.assertIsNone(result)
                    self.assertEqual(result["method"], method)
                    self.assertFalse(result["scoreEligible"])
                    self.assertFalse(result["observed"])
                    self.assertEqual(result["readyAt"], row["readyAt"])
                    for k, v in zip(("depth", "lateral", "height"), xyz, strict=True):
                        self.assertAlmostEqual(result[k], v, places=5)

    def test_crossing_without_filling_gap(self):
        tracker = CausalDepth()
        for i in range(36):
            frame, xyz = packet(i, 50, cross=True)
            if 16 <= i <= 24:
                frame["candidates"] = []
            result = tracker.push(frame)
            if not frame["candidates"]:
                self.assertIsNone(result)
        self.assertEqual(result["method"], "crossed")
        self.assertAlmostEqual(result["depth"], xyz[0], places=5)

    def test_conflict_resets_and_out_of_order_is_rejected(self):
        tracker = CausalDepth()
        for i in range(12):
            tracker.push(packet(i, 30, pair=True)[0])
        frame = packet(12, 30)[0]
        other = packet(12, 30, side=-1)[0]["candidates"][0]
        other["observationId"] = "other"
        frame["candidates"].append(other)
        self.assertIsNone(tracker.push(frame))
        self.assertIsNone(tracker.push(packet(13, 30)[0]))
        with self.assertRaises(ValueError):
            tracker.push(packet(12, 30)[0])

    def test_rejects_unavailable_and_stationary_rays(self):
        tracker = CausalDepth()
        vector = packet(0, 30)[0]["candidates"][0]["direction"]
        for i in range(20):
            frame = packet(i, 30)[0]
            frame["candidates"][0]["direction"] = vector
            self.assertIsNone(tracker.push(frame))
        frame = packet(20, 30)[0]
        frame["candidates"][0]["readyAt"] += 0.1
        with self.assertRaises(ValueError):
            tracker.push(frame)
