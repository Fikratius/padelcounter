"""End-to-end local HTML publication with synthetic Display snapshots only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .physical_board import CourtBoard
from .plai_display import Display


def report(display):
    return {
        "simulated": False,
        "scoreCertified": False,
        "lastScore": display.snapshot(),
        "unawarded": 0,
    }


class TestBoard(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "screen" / "index.html"
        self.display = Display(change_ends=True)

    def check(self, status):
        html = self.path.read_text(encoding="utf8")
        self.assertIn(f'data-state="{status}"', html)
        self.assertIn("Не подтверждён", html)
        self.assertNotIn("https:", html)
        self.assertNotIn("http:", html)
        self.assertTrue(html.endswith("</html>"))
        return html

    def test_empty_start_heartbeat_and_no_result(self):
        with CourtBoard(self.path) as board:
            page = self.check("waiting")
            self.assertIn("Ждём первое решение", page)
            self.assertIn('http-equiv="refresh" content="1"', page)
            self.assertIn("Date.now()", page)
            self.assertNotIn("<td>0</td>", page)
            board.finish(report(self.display))
        self.assertNotIn("Date.now()", self.check("empty"))
        self.assertFalse(board._worker.is_alive())

    def test_awards_are_atomic_and_stop_is_explicit(self):
        with CourtBoard(self.path) as board:
            old = self.path.stat().st_ino
            state = self.display.push(0.2, "near")
            board(state)
            state["points"][0] = "irrelevant"
            self.assertNotEqual(old, self.path.stat().st_ino)
            self.assertIn("<td>15</td>", self.check("live"))
            self.assertIn("Очко № 1 · Пара A", self.check("live"))
            board(self.display.push(1.2, "far"))
            self.assertIn("Очко № 2 · Пара B", self.check("live"))
            board.finish(report(self.display))
        self.check("stopped")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        with self.assertRaises(RuntimeError):
            board(self.display.push(2.2, "near"))

    def test_match_end_including_rule_based_swaps(self):
        with CourtBoard(self.path) as board:
            for i in range(48):
                side = "near" if self.display.snapshot()["nearTeam"] == 0 else "far"
                board(self.display.push(i, side))
            self.check("pending")
            board.finish(report(self.display))
        self.assertIn("6–0, 6–0", self.check("finished"))

    def test_dynamic_ends_and_exception_do_not_leak_text(self):
        with self.assertRaisesRegex(OSError, "camera"), CourtBoard(self.path) as board:
            display = Display()
            board(display.push(1, "near", observed_near=0))
            board(display.push(2, "far", observed_near=1))
            raise OSError("camera <script>unsafe()</script>")
        page = self.check("interrupted")
        self.assertNotIn("unsafe()", page)
        self.assertIn("<td>30</td>", page)

    def test_claimed_success_without_final_report_is_interruption(self):
        with CourtBoard(self.path):
            pass
        self.check("interrupted")

    def test_duplicate_gap_reversal_and_foreign_point_scores_rejected(self):
        a = self.display.push(1, "near")
        b = self.display.push(3, "near")
        for patchdata in (
            {"pointCount": 1},
            {"pointCount": 3},
            {"pointCount": True},
            {"team": 1},
            {"t": 1},
            {"t": 0.9},
            {"points": ["40", "15"]},
            {"status": "contradiction"},
            {"awarded": False},
            {"scoreCertified": True},
        ):
            with self.subTest(patchdata=patchdata):
                with self.assertRaises(ValueError), CourtBoard(self.path) as board:
                    board(a)
                    board({**b, **patchdata})
                self.assertIn("Очко № 1 · Пара A", self.check("conflict"))
                self.path.unlink()

    def test_retracted_award_or_paused_report(self):
        with self.assertRaises(ValueError), CourtBoard(self.path) as board:
            board(self.display.push(1, "near"))
            self.display.push(4, None)
            board.finish(report(self.display))
        self.check("conflict")

    def test_unwritable_board_preserves_last_full_page_and_original_error(self):
        with self.assertRaisesRegex(OSError, "full"), CourtBoard(self.path) as board:
            previous = self.path.read_bytes()
            with patch("os.replace", side_effect=OSError("full")):
                try:
                    board(self.display.push(1, "far"))
                finally:
                    self.assertEqual(previous, self.path.read_bytes())
        self.check("interrupted")

    def test_existing_path_is_not_reused(self):
        self.path.parent.mkdir()
        self.path.write_text("another file")
        with self.assertRaises(FileExistsError), CourtBoard(self.path):
            self.fail("overwrote an existing board")
        self.assertEqual(self.path.read_text(), "another file")

    def test_acquisition_reports_retraction(self):
        with self.assertRaises(ValueError), CourtBoard(self.path) as board:
            board(self.display.push(0.2, "near"))
            raise ValueError("Later observations conflict with displayed score")
        html = self.check("conflict")
        self.assertNotIn('http-equiv="refresh"', html)

    def test_conflicting_or_uncertified_source(self):
        with self.assertRaises(ValueError), CourtBoard(self.path) as board:
            board.finish({**report(self.display), "simulated": True})
        self.check("conflict")
