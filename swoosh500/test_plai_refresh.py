"""Append-only catalogue and intake receipts for private CPU runs."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import plai_refresh as refresh
from .plai_intake_probe import notebook
from .plai_unseen_trial import CATALOG


class RefreshTests(TestCase):
    def setUp(self):
        self.items = json.loads(CATALOG.read_bytes())
        self.after = self.items[-1]
        self.seen = self.items[14:-1]
        self.fresh = ["-227334855_456255003", "-227334855_456255001"]
        self.page = (
            "video"
            + self.fresh[1]
            + " video"
            + self.items[0]
            + " video-999999999_456255002 video"
            + self.fresh[0]
            + " video"
            + self.fresh[1]
            + " video-227334855_4562540015"
        )

    def test_owner_sort_dedup_and_snapshot(self):
        with (
            TemporaryDirectory() as d,
            patch.object(refresh, "build_opener") as opener,
        ):
            opener.return_value.open.side_effect = [
                OSError(),
                io.BytesIO(self.page.encode()),
            ]
            path = Path(d) / "queue.json"
            ids = refresh.refresh(self.items, d, self.after, self.seen)
            self.assertEqual(ids, self.items + self.fresh)
            receipt = json.loads(path.read_bytes())
            self.assertEqual(receipt["order"], self.fresh)
            self.assertEqual(refresh.pinned_queue(path, self.items, receipt), ids)
            for key, bad in [
                ("catalog", self.items + self.fresh[::-1]),
                ("after", self.seen[0]),
                ("seen", []),
                ("order", self.fresh[::-1]),
            ]:
                path.write_text(json.dumps({**receipt, key: bad}))
                with self.assertRaises(ValueError):
                    refresh.pinned_queue(path, self.items, receipt)

    def test_no_skipping_old_queue_or_reusing_reserves(self):
        with self.assertRaisesRegex(ValueError, "current queue"):
            notebook(unseen=(self.after, self.seen[:-1]), refresh_queue=True)
        with patch.object(refresh, "build_opener") as opener:
            with self.assertRaises(ValueError):
                refresh.refresh(self.items, Path("."), self.after, [])
            opener.assert_not_called()
        self.assertEqual(
            refresh.extend(self.items, "video" + self.items[2]), self.items
        )

    def test_cpu_book_bundles_refresh_only_on_request(self):
        params = {"unseen": (self.after, self.seen), "review_seconds": 600}

        def code(**kw):
            return "".join(notebook(**params, **kw)["cells"][0]["source"])

        self.assertNotIn("'swoosh500/plai_refresh.py':", code())
        source = code(refresh_queue=True)
        compile(source, "queue", "exec")
        self.assertIn("'swoosh500/plai_refresh.py':", source)
        self.assertIn("from swoosh500.plai_refresh import run", source)
        self.assertIn(",window_seconds=600)", source)

    def test_resume_from_failed_transfer_preserves_next_recording(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            queue = root / "queue.json"
            report = root / "unseen.json"
            refresh.snapshot(root, self.items + self.fresh, self.after, self.seen, [2])
            info = {
                "order": self.fresh,
                "after": self.after,
                "seen": self.seen,
                "attempts": [{"source": self.fresh[0], "status": "unavailable"}],
                "downloaded": False,
                "windowSeconds": 600,
            }
            report.write_text(json.dumps(info))
            (after, seen), catalog = refresh.advance(queue, report, self.items)
            self.assertEqual(refresh.candidates(catalog, after, seen), self.fresh[1:])
            code = "".join(
                notebook(resume=(queue, report), review_seconds=600)["cells"][0][
                    "source"
                ]
            )
            compile(code, "resume", "exec")
            with (
                patch.object(refresh, "build_opener") as network,
                patch("swoosh500.plai_unseen_review.run") as sample,
            ):
                out = root / "next"
                out.mkdir()
                refresh.run(out, after, seen, catalog, window_seconds=600)
                network.assert_not_called()
                sample.assert_called_once_with(
                    out, after, seen, catalog, window_seconds=600
                )
                self.assertEqual(
                    json.loads((out / "queue.json").read_bytes())["order"],
                    self.fresh[1:],
                )
            info["attempts"][0]["source"] = self.fresh[1]
            report.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                refresh.advance(queue, report, self.items)
