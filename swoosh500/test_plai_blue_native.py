"""Native crop coordinates, isolation and preservation of measured support."""

import unittest
from unittest.mock import patch

import numpy as np

from . import plai_blue_native as blue, plai_scene_extend


class BlueNativeTests(unittest.TestCase):
    def test_crop_translation_and_masks(self):
        def line(x, y):
            return f"0 100 {x} {y} 4 5 16 120 100 110 60 5 60 0 35 14 0 0"

        with patch.object(blue, "FRAMES", 1):
            ids, pixels, _ = blue.packets([line(360, 200)])
            self.assertEqual(ids.tolist(), [0])
            np.testing.assert_allclose(pixels, [[479.75, 194.75]])
            # The first native pixel is clear. Its projected centre is
            # masked, so only the valid second observation may survive.
            _, points, _ = blue.packets([line(88, 114) + line(360, 200)[1:]])
            np.testing.assert_allclose(points, [[479.75, 194.75]])
            with self.assertRaisesRegex(ValueError, "masked"):
                blue.packets([line(632, 1)])
            with self.assertRaisesRegex(ValueError, "masked"):
                blue.packets([line(80, 88)])
            with self.assertRaisesRegex(ValueError, "packet"):
                blue.packets(["2"])

    def test_sustained_motion_ignores_gaps_and_clutter(self):
        def sample(t, speed=3.0, noise=1.0, size=18):
            features = np.zeros((len(t), 23))
            features[:, [4, 11, 14]] = [size, noise, noise]
            return blue.isolated(
                (
                    t,
                    np.c_[450 + t * speed, 200 + t * 0.1],
                    features,
                    np.full(len(t), 0.93),
                )
            )[0]

        ticks = np.arange(12)
        self.assertEqual(len(sample(ticks)), 12)
        self.assertEqual(len(sample(ticks, noise=8)), 0)
        self.assertEqual(len(sample(ticks, size=70)), 0)
        self.assertEqual(len(sample(ticks, speed=0.6)), 0)
        self.assertEqual(len(sample(np.r_[0:4, 8:12])), 0)
        partial = np.delete(ticks, 4)
        np.testing.assert_array_equal(sample(partial), partial)

    def test_refuse_audio_misalignment_and_prior_recovery(self):
        scene = dict(
            source="PLAI",
            offline=True,
            synthetic=True,
            physicalCapture=False,
            scoreEligible=False,
            calibrationCertified=False,
            audioUsed=False,
            positions=[[i / 30, None] for i in range(9000)],
            provenance=[None] * 9000,
        )
        for change in (
            dict(audioUsed=True),
            dict(provenance=["native_far"] * 9000),
            dict(scoreEligible=True),
            dict(positions=[[i / 30 + 0.04, None] for i in range(9000)]),
        ):
            with self.assertRaises(ValueError):
                blue.extend(dict(scene, **change), None)

    def test_refuse_unobserved_or_overwritten_positions(self):
        n = 130
        ts = np.arange(n) / 30
        xyz = np.full((n, 3), np.nan)
        xyz[0] = [5, 12, 1]
        features = np.zeros((n, 23))
        obs = (
            np.arange(1, n),
            np.c_[np.arange(1, n) * 3 + 300, np.full(n - 1, 200)],
            features[1:],
            np.ones(n - 1),
        )
        with patch.object(blue.native, "centres", return_value=obs):
            with patch.object(
                blue.native, "reconstruct", return_value=({0: [5, 13, 1]}, None)
            ):
                with self.assertRaisesRegex(ValueError, "extension"):
                    blue.recover(None, ts, xyz, None, None)
            with patch.object(
                blue.native, "reconstruct", return_value=({6: [5, 13, 1]}, None)
            ):
                with patch.object(
                    plai_scene_extend, "project", return_value=np.array([[700, 200]])
                ):
                    with self.assertRaisesRegex(ValueError, "matching measured"):
                        blue.recover(None, ts, xyz, None, None)
