"""Exercise a mock driver with two opposed analytic arcs and a real board writer."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2

from . import physical_vision
from .physical_board import monitor
from .physical_stream import FrameSet, live_capture
from .test_physical_stream import group
from .test_physical_vision import image, sensor


class Monitor(unittest.TestCase):
    def test_paths(self):
        with TemporaryDirectory() as root:
            dest = Path(root) / "run"
            with self.assertRaises(ValueError):
                monitor(None, root, dest, dest / "screen.html")
            with self.assertRaises(ValueError):
                monitor(
                    None,
                    root,
                    dest,
                    Path(root) / "screen.html",
                    watch_ends=True,
                    fixed_ends=True,
                )

    def test_two_opposite_awards(self):
        # No recorded inputs. Bypass the frozen patch library check for this
        # ball-only fixture and replace the pixel detector by exact projections.
        old = cv2.getNumThreads()
        cv2.setNumThreads(1)
        self.addCleanup(cv2.setNumThreads, old)
        cams = [sensor(i) for i in range(4)]
        lenses = [physical_vision.Lens(i, c) for i, c in enumerate(cams)]
        first = group(0)

        def frames():
            for i in range(660):
                yield FrameSet(
                    *(
                        tuple(n + i * 20_000_000 for n in w)
                        for w in (first.capture_ns, first.arrival_ns)
                    ),
                    first.images,
                )

        def dots():
            for i in range(660):
                t = i % 300 / 50
                side = -1 if i < 300 else 1
                if t < 0.8:
                    xyz = [side * (7 - 7 * t), 0.28, 1.2 + 0.6 * t - 0.7 * t * t]
                elif 1 <= t < 1.86:
                    d = t - 1
                    xyz = [-side * (2 + 6 * d), 0.28, 1.3 + 2.6 * d - 4.55 * d * d]
                else:
                    xyz = None
                yield [
                    image(lens, xyz) if xyz and lens.side * xyz[0] > 0 else None
                    for lens in lenses
                ]

        it = dots()
        with (
            TemporaryDirectory() as root,
            patch.object(
                physical_vision, "Detector", return_value=lambda ims: next(it)
            ),
            patch.object(physical_vision.swoosh, "_check_training"),
        ):
            path = Path(root)
            screen = path / "board.html"
            report = monitor(
                live_capture(cams, frames()),
                path,
                path / "result",
                screen,
                watch_ends=True,
                temporal_depth=True,
            )
            self.assertEqual(report["lastScore"]["points"], ["15", "15"])
            self.assertEqual(report["acquisition"]["frames"], 660)
            self.assertIn('data-state="stopped"', screen.read_text(encoding="utf8"))
            self.assertFalse(report["realTimeCertified"])
            self.assertTrue((path / "result/depth.jsonl").is_file())
