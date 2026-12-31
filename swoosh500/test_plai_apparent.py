"""Synthetic lens controls, independent of recordings and score labels."""

import importlib.util
import math
import unittest

import numpy as np

HAS_VIDEO = all(importlib.util.find_spec(name) for name in ("av", "cv2"))
if HAS_VIDEO:
    from .plai_apparent import Lens, combine, measure, plane


CAM = {
    "name": "C3",
    "id": "1:0",
    "side": 1,
    "fx": 224,
    "fy": 200,
    "k1": 0,
    "f": [0, 1, 0],
    "r": [1, 0, 0],
    "up": [0, 0, 1],
}
SCALE = 0.0325 * math.sqrt(224 * 200)
Y, X = np.ogrid[-15:16, -15:16]
DISC = X**2 + Y**2 <= 4
DISTANCE = SCALE / math.sqrt(DISC.sum() / math.pi)


def replay(missing=(), blank=(), dropped=()):
    lens = Lens(CAM)
    for i in range(13):
        ready = i / 30 + 0.2
        dx = 8 * (i - 9)
        norm = math.hypot(224, dx)
        ray = {
            "camera": "1:0",
            "side": 1,
            "observationId": f"{i}/C3",
            "readyAt": ready,
            "direction": [224 / norm, dx / norm, 0],
            "origin": [0.075, -0.06, 0.76],
            "angularSigma": 0.004,
            "provenance": "input_ray",
        }
        rays = [dict(ray, camera="1:1", observationId=f"{i}/C4")]
        if i not in missing:
            rays.append(ray)
        frame = np.full((400, 640), 40, dtype=np.uint8)
        if i not in blank:
            frame[185:216, 305 + dx : 336 + dx][DISC] = 200
        yield lens.push(i, ready, rays, None if i in dropped else frame)


@unittest.skipUnless(HAS_VIDEO, "requires PyAV and OpenCV")
class ApparentTests(unittest.TestCase):
    def test_axes_and_rear_ray(self):
        self.assertEqual(plane(CAM, [1, 0, 0]), (320, 200, SCALE))
        u, v, scale = plane(CAM, [2 / 3, 2 / 3, 1 / 3])
        self.assertAlmostEqual(u, 544)
        self.assertAlmostEqual(v, 100)
        self.assertGreater(scale, SCALE)
        with self.assertRaises(ValueError):
            plane(CAM, [-1, 0, 0])

    def test_temporal_contrast_and_centring(self):
        bg = np.full((31, 31), 40, dtype=np.uint8)
        frame = bg.copy()
        frame[DISC] = 200
        self.assertAlmostEqual(measure(0, 0, SCALE, frame, bg), DISTANCE)
        self.assertIsNone(measure(0, 0, SCALE, frame, frame))
        self.assertIsNone(measure(0, 0, SCALE, np.roll(frame, 2, axis=1), bg))
        frame[15, :16] = 200
        self.assertIsNone(measure(0, 0, SCALE, frame, bg))

    def test_fit_requires_consistent_motion_and_target(self):
        self.assertAlmostEqual(combine([(0, 2), (1, 2.2), (3, 2.6)], 1), 2.2)
        self.assertIsNone(combine([(0, 2), (1, 2.2)], 1))
        self.assertIsNone(combine([(0, 2), (2, 2.4), (3, 2.6)], 1))
        self.assertIsNone(combine([(0, 2), (1, 4), (2, 6)], 1))
        self.assertIsNone(combine([(0, 2), (1, 5), (2, 2)], 1))

    def test_moving_disc_lag_and_provenance(self):
        outputs = list(replay())
        self.assertEqual(outputs[:9], [None] * 9)
        self.assertEqual(outputs[9]["observationId"], "6/C3")
        result = outputs[12]
        self.assertEqual(result["observationId"], "9/C3")
        self.assertEqual(result["camera"], "1:0")
        self.assertAlmostEqual(result["t"], 9 / 30)
        self.assertAlmostEqual(result["readyAt"], 12 / 30 + 0.2)
        self.assertAlmostEqual(result["distanceM"], DISTANCE, delta=0.02)
        self.assertCountEqual(
            result["supportIds"], [f"{i}/C3" for i in (6, 7, 8, 10, 11, 12)]
        )
        self.assertIs(result["observed"], False)
        self.assertIs(result["scoreEligible"], False)

    def test_never_fill_missing_centre(self):
        for field in ("missing", "blank", "dropped"):
            with self.subTest(field=field):
                self.assertIsNone(list(replay(**{field: [9]}))[12])

    def test_two_readings_plus_foreign_rays_are_insufficient(self):
        self.assertIsNone(list(replay(missing=(6, 7, 8, 11, 12)))[12])

    def test_background_needs_two_of_three_even_lags(self):
        self.assertIsNone(list(replay(dropped=(3, 5)))[12])
        self.assertIsNotNone(list(replay(dropped=(3, 4)))[12])

    def test_reject_clock_discontinuity(self):
        lens = Lens(CAM)
        lens.push(0, 0.2, [], None)
        for index, ready in [(2, 0.4), (1, 0.1), (1, math.nan)]:
            with self.assertRaises(ValueError):
                lens.push(index, ready, [], None)
