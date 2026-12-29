"""Native 50 Hz capture, rate validation, and synchronized scaled previews."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from . import swoosh
from .plai_mosaic import _frames, observations
from .test_plai_mosaic import LENS, Camera
from .test_swoosh import camera_manifest, player_header


class NativeCamera(Camera):
    def retrieve(self):
        return True, np.full((800, 1280, 3), self.n * 30, np.uint8)


class NativeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pixels = self.root / "in" / "pixels"
        self.pixels.mkdir(parents=True)
        self.meta = dict(camera_manifest(), width=1280, height=800, fps=50, count=4)
        self.clocks = [
            [[i / 50, i / 50 + 0.02, True] for i in range(4)] for _ in range(4)
        ]
        (self.pixels / "video.json").write_text(json.dumps(self.meta))
        (self.pixels / "clock.json").write_text(json.dumps(self.clocks))
        for file in swoosh.VIDEOS:
            (self.pixels / file).write_text(file)

    def test_manifest_must_match_every_stream(self):
        lens = {
            "codec_type": "video",
            "width": 1280,
            "height": 800,
            "nb_frames": "4",
            "avg_frame_rate": "50/1",
        }
        with patch.object(swoosh.subprocess, "check_output") as probe:
            probe.return_value = json.dumps({"streams": [lens]})
            self.assertEqual(len(swoosh.isolated(self.pixels)), 6)
            for bad in (
                {"width": 640},
                {"avg_frame_rate": "30/1"},
                {"nb_frames": "3"},
            ):
                probe.return_value = json.dumps({"streams": [dict(lens, **bad)]})
                with self.assertRaises(ValueError):
                    swoosh.isolated(self.pixels)
        self.clocks[2][3][0] = 0.1
        with self.assertRaises(ValueError):
            swoosh.metadata(self.meta, self.clocks)

    def test_original_rate_skips_small_patch_supplement(self):
        with (
            patch("swoosh500.plai_rig_pixels.pixels") as detector,
            patch("swoosh500.plai_luma.predict") as extra,
        ):
            result = swoosh.detect(self.pixels, self.root / "assets", self.root)
            detector.assert_called_once_with(self.root / "pixels", self.root / "base")
            extra.assert_not_called()
            self.assertEqual(result, self.root / "base" / "optical.jsonl")

    def test_half_rate_preview_scales_positions_not_exposure_times(self):
        cameras = [
            dict(LENS, fx=440, fy=400, name=f"C{i + 1}", id=str(i)) for i in range(4)
        ]
        journal = self.root / "optical.jsonl"
        rows = [
            {
                "t": i / 50,
                "candidates": [{"camera": "0", "direction": [1, 0.5, 0.5]}] if not i else [],
            }
            for i in range(4)
        ]
        swoosh.write(journal, [dict(player_header(), fps=50)] + rows)
        with self.assertRaises(ValueError):
            observations(journal, 4, 30)
        out = io.BytesIO()
        _frames(
            cameras,
            [NativeCamera() for _ in range(4)],
            observations(journal, 4, 50),
            out,
            2,
        )
        raw = np.frombuffer(out.getvalue(), np.uint8).reshape(2, 1200, 1280)
        a, b = [cv2.cvtColor(x, cv2.COLOR_YUV2BGR_I420) for x in raw]
        self.assertGreater(a[100, 441, 2], 180)
        self.assertLess(abs(int(b[100, 441, 2]) - 60), 5)
        self.assertEqual(cameras[0]["fx"], 440)
