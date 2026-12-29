"""Private queue scheduling is independent of the ball, score and outcomes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import plai_unseen_review as review
from .test_plai_intake_probe import CATALOG


class UnseenReview(TestCase):
    def test_long_extract_metadata_tracks_selected_duration(self):
        from unittest.mock import MagicMock

        src = MagicMock()
        src.streams = MagicMock(video=[MagicMock(width=1920, height=1080, time_base=1)])
        src.streams.__len__.return_value = 1
        reader, writer = MagicMock(), MagicMock()
        reader.__enter__.return_value = src
        with (
            TemporaryDirectory() as td,
            patch("av.open", side_effect=[reader, writer]),
            patch.object(review, "exposed", return_value=True),
            patch.object(review, "downsample", return_value=SimpleNamespace()),
            patch.object(
                review, "window", return_value=[(0, 200, None), (17999, 200, None)]
            ) as take,
        ):
            movie = Path(td) / "masked.mp4"
            movie.touch()
            result = review.extract(None, movie, 1000, window_seconds=600)
            self.assertEqual(take.call_args.args[1:], (200, 18000))
            self.assertEqual(result["frames"], 18000)
            self.assertEqual(result["end"], 800)

    def test_skip_reserved_seen_and_cursor_across_wrap(self):
        seen = CATALOG[14:17] + [CATALOG[-1]]
        order = review.candidates(CATALOG, CATALOG[-1], seen)
        self.assertEqual(order, CATALOG[17:25])
        self.assertEqual(review.candidates(CATALOG, CATALOG[14], CATALOG[14:]), [])
        for bad in (CATALOG[5], "missing"):
            with self.assertRaises(ValueError):
                review.candidates(CATALOG, bad, [])
            with self.assertRaises(ValueError):
                review.candidates(CATALOG, CATALOG[-1], [bad])

    def test_no_trimming_or_skipping_broken_intervals(self):
        def read(stamps):
            return list(review.window((SimpleNamespace(time=t) for t in stamps), 10, 3))

        clean = read([9, 10.01, 10.043, 10.077, 12])
        self.assertEqual([x[:2] for x in clean], [(i, 10.01) for i in range(3)])
        for bad in (
            [],
            [10],
            [10, 10.04, 10.07],
            [10, 9, 10.033],
            [10.11, 10.143, 10.177],
            [10, None],
        ):
            with self.assertRaises(ValueError):
                read(bad)

    def test_received_artifact_is_masked_only(self):
        def extract(video, movie, seconds, *, window_seconds):
            self.assertEqual(window_seconds, 180)
            self.assertEqual(seconds, 1150)
            movie.write_bytes(b"masked")
            return {"overlayMasked": True, "wallMasked": True}

        with (
            TemporaryDirectory() as td,
            patch.object(review, "eligible", return_value=True),
            patch.object(review, "receive", side_effect=[False, True]) as fetch,
            patch.object(review, "silent_copy"),
            patch.object(review, "inspect", return_value={"seconds": 1150}),
            patch.object(review, "extract", side_effect=extract),
        ):
            root = Path(td)
            review.run(root, CATALOG[14], [], CATALOG)
            report = json.loads((root / "unseen.json").read_text())
            self.assertEqual(report["source"], CATALOG[16])
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(
                (root / ("masked" + CATALOG[16] + ".mp4")).read_bytes(), b"masked"
            )
            self.assertEqual(len(list(root.iterdir())), 2)
            for key in ("audioUsed", "automaticLabels", "training"):
                self.assertIs(report[key], False)

    def test_exposure_excludes_displays_and_row_padding(self):
        import numpy as np

        raw = np.full((540, 992), 255, dtype=np.uint8)
        raw[168:, :960] = 28
        frame = SimpleNamespace(
            width=960,
            height=540,
            planes=[type("Plane", (bytearray,), {"line_size": 992})(raw.tobytes())],
        )
        self.assertFalse(review.exposed(frame))
        # A stationary court is also valid. Do not select by player motion.
        raw[300:310, :960] = 170
        frame.planes[0][:] = raw.tobytes()
        self.assertTrue(review.exposed(frame))

    def test_black_window_advances_to_next_source_without_moving_offset(self):
        def extract(video, movie, seconds, *, window_seconds):
            self.assertEqual(window_seconds, 180)
            movie.write_bytes(b"private")
            if len(attempts) == 0:
                attempts.append(seconds)
                raise review.DarkWindow
            return {"exposedSamples": 1}

        attempts = []
        with (
            TemporaryDirectory() as td,
            patch.object(review, "eligible", return_value=True),
            patch.object(review, "receive", return_value=True),
            patch.object(review, "silent_copy"),
            patch.object(review, "inspect", return_value={"seconds": 1400}),
            patch.object(review, "extract", side_effect=extract),
        ):
            root = Path(td)
            review.run(root, CATALOG[14], [], CATALOG)
            report = json.loads((root / "unseen.json").read_text())
            self.assertEqual(
                report["attempts"][0],
                {
                    "source": CATALOG[15],
                    "status": "invalid_media",
                    "error": "DarkWindow",
                },
            )
            self.assertEqual(report["source"], CATALOG[16])
            self.assertEqual(len(list(root.glob("*.mp4"))), 1)
            self.assertEqual(report["exposedSamples"], 1)

    def test_bounded_failure_and_notebook_payload(self):
        with (
            TemporaryDirectory() as td,
            patch.object(review, "eligible", return_value=True),
            patch.object(review, "receive", return_value=False) as fetch,
        ):
            review.run(Path(td), CATALOG[15], [], CATALOG)
            self.assertEqual(fetch.call_count, 2)
            report = json.loads((Path(td) / "unseen.json").read_text())
            self.assertFalse(report["downloaded"])
            self.assertNotIn("http", str(report))
        book = review.notebook(unseen=(CATALOG[15], [CATALOG[14]]))
        code = "".join(book["cells"][0]["source"])
        compile(code, "intake", "exec")
        self.assertIn("from swoosh500.plai_unseen_review import run, Path", code)
        self.assertIn("swoosh500/plai_native_review.py", code)
        with self.assertRaises(ValueError):
            review.notebook(
                unseen=(CATALOG[15], []), native_review=(CATALOG[15], "2" * 64)
            )

    def test_planned_long_review_notebook(self):
        book = review.notebook(unseen=(CATALOG[15], []), review_seconds=600)
        code = "".join(book["cells"][0]["source"])
        compile(code, "intake", "exec")
        runner = next(
            line.strip() for line in code.splitlines() if line.startswith("    runner=")
        )
        self.assertIn("window_seconds=600", runner)
        self.assertIn("600 s window", code)
        for value in (181, 0, True, 600.0):
            with self.assertRaises(ValueError):
                review.notebook(unseen=(CATALOG[15], []), review_seconds=value)
        with self.assertRaises(ValueError):
            review.notebook(review_seconds=600)
