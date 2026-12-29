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
        def extract(video, movie, seconds):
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
