"""A provisional forecast can never close the capture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .physical_board import CourtBoard
from .plai_display import Display
from .plai_score_view import render
from .swoosh import scoreboard, finish, write, sha
from .test_swoosh import player_header


class ProvisionalFinish(TestCase):
    def calls(self):
        return [
            dict(t=i * 10.0, availableAt=i * 10.0 + 2, side="near", scoreEligible=False)
            for i in range(51)
        ]

    def test_status_and_forecast_prefix(self):
        events = self.calls()
        all_scores, latest = scoreboard(events, False, [], provisional_end=True)
        prefix, end = scoreboard(events[:48], False, [], provisional_end=True)
        self.assertEqual(prefix, all_scores[:48])
        self.assertEqual(end["status"], "finish_pending")
        self.assertEqual(latest["status"], "finish_disputed")
        self.assertEqual(latest["pointCount"], 48)
        self.assertEqual(latest["setScores"], [[6, 0], [6, 0]])
        self.assertTrue(all(not s["awarded"] for s in all_scores[48:]))
        self.assertEqual(scoreboard(events[:48], False)[1]["status"], "finished")
        with self.assertRaises(ValueError):
            render(events, [], all_scores, 0, 510, False, swaps=[])
        self.assertIn(
            "finish_disputed",
            render(
                events, [], all_scores, 0, 510, False, swaps=[], provisional_end=True
            ),
        )

    def test_capture_can_end_before_confirmation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "screen.html"
            d = Display(provisional_end=True)
            with CourtBoard(path) as board:
                for i in range(48):
                    board(d.push(i, "near"))
                self.assertIn('data-state="pending"', path.read_text())
                board.finish(
                    dict(
                        simulated=False,
                        scoreCertified=False,
                        unawarded=0,
                        lastScore=d.snapshot(),
                    )
                )
            self.assertIn("не подтверждён", path.read_text())
            self.assertIn('data-state="end_review"', path.read_text())

    def test_pipeline_uses_projected_end_and_persists_later_detections(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "out"
            dest.mkdir()
            optical = root / "in"
            write(optical, [player_header(), dict(t=509, readyAt=509.1)])
            calls = self.calls()
            summary = dict(
                schema="quartet-phases-v1",
                scoreEligible=False,
                opticalSha256=sha(optical),
                forecastSha256=write(root / "events.jsonl", calls),
                phaseSha256=write(
                    root / "phases.jsonl",
                    [dict(at=c["availableAt"], phase="point") for c in calls],
                ),
                excludedSha256=write(root / "excluded.jsonl", []),
            )
            (root / "summary.json").write_text(json.dumps(summary))
            report = finish(optical, root, dest, False, [])
            self.assertTrue(report["provisionalEnd"])
            self.assertEqual(report["unawarded"], 3)
            self.assertEqual(report["lastScore"]["status"], "finish_disputed")
            self.assertEqual(len((dest / "events.jsonl").read_text().splitlines()), 51)
