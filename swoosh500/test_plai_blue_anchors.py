"""Tests for the sparse blue-court anchor producer and its safety boundary."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import plai_blue_anchors as blue
from .plai_blue_court import positions as local_positions
from .plai_flash_scene import project


def sample(i, x=455.0, y=215.0):
    return dict(
        frame=i,
        t=round(i / 30, 6),
        x=float(x),
        y=float(y),
        readyFrame=i + 12,
        appearance=0.6,
        provenance="source_candidate",
        scoreEligible=False,
    )


class BluePacketTest(unittest.TestCase):
    def test_reject_non_observations(self):
        valid = sample(20)
        self.assertEqual(list(blue.candidates([valid])), [valid])
        for change in (
            dict(score=1),
            dict(x=338, y=152),
            dict(x=621, y=89),
            dict(readyFrame=30),
            dict(appearance=1.1),
            dict(t=float("nan")),
            dict(y=False),
            dict(frame=8988, readyFrame=9000),
        ):
            with self.assertRaisesRegex(ValueError, "masked"):
                list(blue.candidates([dict(valid, **change)]))


@unittest.skipUnless(
    importlib.util.find_spec("cv2") and importlib.util.find_spec("scipy"),
    "OpenCV and SciPy required for calibration",
)
class BlueAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam, _ = blue.geometry()
        t = np.arange(26) / 30
        cls.xyz = np.c_[3 + 4 * t, 6 + 8 * t, 1 + 4.4 * t - 4.905 * t * t]
        cls.static = [sample(i) for i in range(100, 305)]
        cls.rows = [
            sample(10 + i, x, y) for i, (x, y) in enumerate(project(cls.cam, cls.xyz))
        ]
        cls.rows.extend(cls.static)

    def test_no_model_or_filled_gaps(self):
        scene = blue.positions(self.cam, self.rows)
        self.assertEqual(len(scene["positions"]), 9000)
        self.assertEqual(scene["coverage"]["estimatedDepths"], 0)
        self.assertEqual(scene["coverage"]["gravityAnchors"], len(self.xyz))
        self.assertGreater(scene["coverage"]["movingAnchors"], 0)
        self.assertLess(scene["coverage"]["maxReprojectionPx"], 1e-5)
        self.assertIs(scene["scoreEligible"], False)
        self.assertIs(scene["physicalCapture"], False)
        for i, ((t, xyz), tag) in enumerate(
            zip(scene["positions"], scene["provenance"], strict=True)
        ):
            self.assertAlmostEqual(t, i / 30)
            if 10 <= i < 36:
                self.assertEqual(tag, "gravity_anchor")
                np.testing.assert_allclose(xyz, self.xyz[i - 10], atol=1e-5)
            else:
                self.assertIsNone(tag)
                self.assertIsNone(xyz)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn required")
    def test_local_fit_stays_guarded(self):
        with self.assertRaisesRegex(ValueError, "Insufficient local arcs"):
            local_positions(self.cam, self.rows, 9000)

    def test_reject_missing_or_untrusted_input(self):
        for rows, error in (
            ([], "Too few"),
            (self.static, "No consistent"),
            ([sample(1), sample(1)], "ordered"),
            ([dict(sample(1), scoreEligible=True)], "ordered"),
            ([dict(sample(1), t=10)], "ordered"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                blue.positions(self.cam, rows)

    def test_bad_video_does_not_publish_scene(self):
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "source.jsonl", Path(tmp) / "scene.json"
            src.write_text("\n".join(map(json.dumps, self.rows)))
            with patch.object(blue, "players", side_effect=ValueError("Missing masks")):
                with self.assertRaisesRegex(ValueError, "Missing masks"):
                    blue.run(None, src, out)
            self.assertFalse(out.exists())
