"""Analytical trajectories in all net lenses, never using match annotations."""

import json
import unittest
from math import expm1, hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_floor_range import FloorRange, forecast


def flight(
    side=1,
    lens=0,
    fps=30,
    contact=0.509,
    depth=5.4,
    lateral=1.8,
    floor=0.0325,
    outgoing=3.6,
    sigma=0.002,
):
    # Intentionally use horizontal retention and linear drag different from the fit.
    for i in range(fps):
        t = i / fps
        dt = t - contact
        tau = -expm1(-0.19 * dt) / 0.19
        run = tau * (1 if dt < 0 else 0.87)
        point = (
            side * (depth + 6 * run),
            lateral - 2 * run,
            floor + (-5.1 if dt < 0 else outgoing) * tau - 9.81 * (dt - tau) / 0.19,
        )
        origin = (0.075 if side > 0 else 0.015, 0.06 if lens else -0.06, 0.76)
        vec = [x - u for x, u in zip(point, origin, strict=True)]
        ray = {
            "camera": f"{side}:{lens}",
            "origin": origin,
            "side": side,
            "direction": [v / hypot(*vec) for v in vec],
            "angularSigma": sigma,
            "observationId": f"{i}/{side}/{lens}",
            "provenance": "input_ray",
            "readyAt": t + 0.2,
        }
        yield {"t": t, "readyAt": t + 0.2, "candidates": [ray]}, point


def estimate(frames, camera="1:0"):
    tracker = FloorRange(camera)
    return [p for r in frames for p in tracker.push(r)]


class FloorRangeTests(unittest.TestCase):
    def test_same_reversal_at_racket_height(self):
        for fps in (30, 50):
            floor = estimate([r for r, _ in flight(fps=fps)])
            racket = estimate([r for r, _ in flight(fps=fps, floor=0.2125)])
            self.assertTrue(floor and racket)
            self.assertTrue(all(p["floorMargin"] > 0 for p in floor))
            self.assertTrue(
                all(p["floorMargin"] < 0 and not p["scoreEligible"] for p in racket)
            )

    def test_between_exposures(self):
        for side in (-1, 1):
            for lens in (0, 1):
                for fps in (30, 50):
                    with self.subTest(side=side, lens=lens, fps=fps):
                        camera = f"{side}:{lens}"
                        frames, points = zip(*flight(side, lens, fps), strict=True)
                        actual = estimate(frames, camera)
                        self.assertGreaterEqual(len(actual), 8)
                        self.assertEqual(
                            [p["t"] for p in actual], sorted({p["t"] for p in actual})
                        )
                        for p in actual:
                            x, y, z = points[round(p["t"] * fps)]
                            self.assertAlmostEqual(p["depth"], side * x, delta=0.15)
                            self.assertAlmostEqual(p["lateral"], y, delta=0.1)
                            self.assertAlmostEqual(p["height"], z, delta=0.04)
                            self.assertAlmostEqual(p["bounceAt"], 0.509, delta=0.005)
                            self.assertFalse(p["observed"] or p["scoreEligible"])
                            self.assertEqual(p["camera"], camera)
                            self.assertLessEqual(p["readyAt"] - p["t"], 0.67)
                            self.assertNotIn(p["observationId"], p["supportIds"])

    def test_causal_release_and_blind_other_lenses(self):
        frames = [r for r, _ in flight()]
        actual = estimate(frames)
        self.assertTrue(actual)
        end = actual[0]["readyAt"]
        self.assertEqual(estimate([r for r in frames if r["readyAt"] < end]), [])
        self.assertEqual(estimate([r for r in frames if r["readyAt"] <= end]), actual)
        other = [r for r, _ in flight(lens=1, depth=8.0)]
        self.assertEqual(estimate(other), [])
        combined = [
            dict(r, candidates=q["candidates"] + r["candidates"])
            for q, r in zip(other, frames, strict=True)
        ]
        self.assertEqual(estimate(combined), actual)

    def test_never_fill_missed_frame(self):
        frames = [r for r, _ in flight()]
        frames[14]["candidates"] = []
        actual = estimate(frames)
        self.assertTrue(actual)
        self.assertNotIn(frames[14]["t"], [p["t"] for p in actual])
        for i in range(13, 18):
            frames[i]["candidates"] = []
        self.assertEqual(estimate(frames), [])

    def test_ambiguous_and_missing_scale(self):
        frames = [r for r, _ in flight()]
        duplicate = dict(frames[15]["candidates"][0], observationId="other")
        frames[15]["candidates"].append(duplicate)
        self.assertEqual(estimate(frames), [])
        for params in [
            {"sigma": 0.03},
            {"outgoing": -2.0},
            {"outgoing": 8.0},
            {"floor": 0.6},
            {"lateral": 6.0},
            {"depth": 11.0},
        ]:
            with self.subTest(params=params):
                self.assertEqual(estimate([r for r, _ in flight(**params)]), [])

    def test_clock_inputs_and_forecast(self):
        frames = [r for r, _ in flight()]
        with self.assertRaises(ValueError):
            FloorRange("unknown")
        with self.assertRaises(ValueError):
            estimate([frames[0], frames[0]])
        with self.assertRaises(ValueError):
            estimate([dict(frames[0], readyAt=0.1)])
        h = {
            "schema": "swoosh-rays-v1",
            "matchId": "fixture",
            "clockId": "twin-pixels",
            "fps": 30,
            "mountSide": 1,
            "firstServerSide": 1,
            "nearTeam": 0,
            "start": 0.0,
            "format": "golden",
            "setsToWin": 2,
        }
        with TemporaryDirectory() as d:
            path = Path(d) / "mono.jsonl"
            path.write_text("\n".join(map(json.dumps, [h, *frames])))
            self.assertEqual(list(forecast(path, "1:0")), estimate(frames))
            path.write_text("\n".join(map(json.dumps, [h, *frames[1:]])))
            with self.assertRaises(ValueError):
                list(forecast(path, "1:0"))
