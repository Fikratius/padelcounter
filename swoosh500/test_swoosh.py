"""Interoperability and failure tests for the one-command scoring path."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
from . import swoosh


def player_header():
    return dict(
        schema="swoosh-rays-v1",
        matchId="test",
        clockId="twin-pixels",
        fps=30,
        mountSide=1,
        firstServerSide=1,
        nearTeam=0,
        start=0,
        format="golden",
        setsToWin=2,
    )


def camera_manifest():
    cameras = [
        dict(name=f"C{i + 1}", side=s, id=f"{s}:{i % 2}")
        for i, s in enumerate((-1, -1, 1, 1))
    ]
    return dict(
        synthetic=True,
        physicalCapture=False,
        cameras=cameras,
        width=640,
        height=400,
        count=1,
        mount=1,
        fps=30,
    )


class SwooshTests(TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.path = Path(self.scratch.name)
        self.folder = self.path / "pixels"
        self.folder.mkdir()
        self.times = [[[0, 0.02, True]] for _ in range(4)]

    def test_four_unique_cameras_and_manifests(self):
        for key in swoosh.VIDEOS:
            (self.folder / key).write_text(key)
        (self.folder / "video.json").write_text(json.dumps(camera_manifest()))
        (self.folder / "clock.json").write_text(json.dumps(self.times))
        one = dict(
            codec_type="video",
            width=640,
            height=400,
            nb_frames="1",
            avg_frame_rate="30/1",
        )
        data = json.dumps(dict(streams=[one]))
        with patch.object(
            swoosh.subprocess, "check_output", return_value=data
        ) as probe:
            self.assertEqual(len(swoosh.isolated(self.folder)), 6)
            probe.return_value = json.dumps(
                dict(streams=[one, dict(codec_type="audio")])
            )
            with self.assertRaises(ValueError):
                swoosh.isolated(self.folder)
            probe.return_value = data
            (self.folder / "C2.mp4").write_text("C1.mp4")
            with self.assertRaises(ValueError):
                swoosh.isolated(self.folder)
        (self.folder / "score.json").write_text("{}")
        with self.assertRaises(ValueError):
            swoosh.isolated(self.folder)

    def test_swap_and_broken_clocks(self):
        meta = camera_manifest()
        for update in (
            dict(physicalCapture=True),
            dict(synthetic=False),
            dict(cameras=meta["cameras"][::-1]),
            dict(fps=50),
        ):
            with self.assertRaises(ValueError):
                swoosh.metadata(dict(meta, **update), self.times)
        for bad in (
            [],
            [[1, 0.02, True]],
            [[0, -0.1, True]],
            [[0, 0.4, True]],
            [[0, 0.02, 1]],
        ):
            with self.assertRaises(ValueError):
                swoosh.metadata(meta, self.times[:3] + [bad])

    def test_single_score_ledger_and_ends(self):
        rows = [
            dict(t=i, availableAt=i + 0.4, side="near", scoreEligible=False)
            for i in range(5)
        ]
        changed, current = swoosh.scoreboard(rows, True)
        fixed, _ = swoosh.scoreboard(rows, False)
        self.assertEqual(changed[3]["games"], [1, 0])
        self.assertEqual(changed[4]["points"], ["0", "15"])
        self.assertEqual(fixed[4]["points"], ["15", "0"])
        self.assertEqual(current["t"], 4.4)
        for update in (
            dict(manual=True),
            dict(scoreEligible=True),
            dict(confirmed=True),
            dict(availableAt=0),
            dict(side="unknown"),
        ):
            with self.assertRaises(ValueError):
                swoosh.scoreboard([dict(rows[1], **update)], False)

    def test_phase_and_score_publications_match(self):
        optical = self.path / "test.jsonl"
        swoosh.write(
            optical, [player_header(), dict(t=0, readyAt=0.2), dict(t=4, readyAt=4.2)]
        )
        temp = self.path / "staged"
        temp.mkdir()
        data = dict(
            schema="quartet-phases-v1",
            scoreEligible=False,
            opticalSha256=swoosh.sha(optical),
            forecastSha256=swoosh.write(
                temp / "events.jsonl",
                [dict(t=2, availableAt=4, side="far", scoreEligible=False)],
            ),
            phaseSha256=swoosh.write(
                temp / "phases.jsonl", [dict(at=2, phase="point")]
            ),
            excludedSha256=swoosh.write(temp / "excluded.jsonl", []),
        )
        (temp / "summary.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "clocks"):
            swoosh.finish(optical, temp, self.path, False)
        (temp / "events.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "changed"):
            swoosh.finish(optical, temp, self.path, False)

    def test_does_not_replace_previous_run_or_publish_partial_data(self):
        with self.assertRaises(FileExistsError):
            swoosh.run(self.path, self.folder, optical=self.path / "in")
        with self.assertRaises(ValueError):
            swoosh.run(
                self.path,
                self.path / "out",
                optical=self.path / "in",
                pixels=self.folder,
            )
        with self.assertRaises(ValueError):
            swoosh.run(self.path, self.folder / "out", pixels=self.folder)
        p = self.path / "in"
        p.write_text("{}")
        with (
            patch.object(swoosh, "_check_training"),
            patch.object(swoosh.plai_phases, "judge", side_effect=ValueError),
        ):
            with self.assertRaises(ValueError):
                swoosh.run(self.path, self.path / "out", optical=p)
        self.assertFalse((self.path / "out").exists())
        self.assertEqual(list(self.path.glob(".swoosh-*")), [])

    def test_finish_reads_last_of_several_ticks_and_publishes_replay(self):
        optical = self.path / "optical.jsonl"
        swoosh.write(
            optical, [player_header()] + [dict(t=i, readyAt=i + 0.2) for i in range(6)]
        )
        root = self.path / "draft"
        root.mkdir()
        record = dict(
            schema="quartet-phases-v1",
            scoreEligible=False,
            opticalSha256=swoosh.sha(optical),
            forecastSha256=swoosh.write(
                root / "events.jsonl",
                [dict(t=2, availableAt=4, side="far", scoreEligible=False)],
            ),
            phaseSha256=swoosh.write(
                root / "phases.jsonl",
                [dict(at=0.2, phase="preparation"), dict(at=4, phase="point")],
            ),
            excludedSha256=swoosh.write(root / "excluded.jsonl", []),
        )
        (root / "summary.json").write_text(json.dumps(record))
        result = swoosh.finish(optical, root, self.path, True)
        self.assertEqual(result["end"], 5.2)
        self.assertEqual(result["lastScore"]["points"], ["0", "15"])
        self.assertEqual(result["scoreSha256"], swoosh.sha(self.path / "score.jsonl"))
        self.assertTrue((self.path / "index.html").is_file())
