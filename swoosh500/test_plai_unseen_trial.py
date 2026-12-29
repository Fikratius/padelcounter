"""The runner must keep calibration inputs and previous receipts out of judging."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import plai_unseen_trial as trial
from .test_plai_intake_probe import CATALOG


class Trial(TestCase):
    def setUp(self):
        order = trial.candidates(CATALOG, CATALOG[14], [])
        self.report = {
            "after": CATALOG[14],
            "seen": [],
            "order": order,
            "attempts": [{"source": order[0], "status": "sampled"}],
            "source": order[0],
            "downloaded": True,
            "audioUsed": False,
            "training": False,
            "automaticLabels": False,
            "wallMasked": True,
            "overlayMasked": True,
            "fps": 30,
            "frames": 5400,
            "seconds": 1000,
            "first": 200.01,
            "end": 380.01,
            "videoSha256": "a" * 64,
            "maskedSha256": "b" * 64,
        }

    def test_refuse_ambiguous_source_and_wrong_clock(self):
        trial.validate(self.report, CATALOG, [], "b" * 64)
        for k, v in (
            ("after", CATALOG[-1]),
            ("source", CATALOG[20]),
            ("attempts", []),
            ("order", []),
            ("frames", 5401),
            ("first", 201),
            ("end", 379),
            ("fps", 8),
            ("exposedSamples", 0),
            ("exposedSamples", True),
            ("exposedSamples", 181),
            ("wallMasked", False),
            ("audioUsed", True),
            ("training", True),
            ("automaticLabels", True),
            ("maskedSha256", "e" * 64),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                trial.validate({**self.report, k: v}, CATALOG, [], "b" * 64)

    def test_long_clip_requires_the_original_plan(self):
        long = {
            **self.report,
            "end": 800.01,
            "frames": 18000,
            "exposedSamples": 600,
            "windowSeconds": 600,
        }
        trial.validate(long, CATALOG, [], "b" * 64, window_seconds=600)
        with self.assertRaises(ValueError):
            trial.validate(long, CATALOG, [], "b" * 64)
        for change in (
            {"frames": 5400},
            {"end": 380.01},
            {"windowSeconds": 180},
            {"exposedSamples": 601},
            {"windowSeconds": 600.0},
        ):
            with self.assertRaises(ValueError):
                trial.validate(
                    {**long, **change}, CATALOG, [], "b" * 64, window_seconds=600
                )

    def test_previous_source_digest_even_with_another_id(self):
        previous = {"source": CATALOG[-2], "videoSha256": "c" * 64}
        trial.validate(self.report, CATALOG, [previous], "b" * 64)
        for same in [
            {"videoSha256": "a" * 64},
            {"source": self.report["source"]},
            {"maskedSha256": "b" * 64},
        ]:
            with self.assertRaises(ValueError):
                trial.validate(self.report, CATALOG, [{**previous, **same}], "b" * 64)

    def test_only_pixels_passed_and_no_results_on_corruption(self):
        def reconstruct(video, model, marks, dest, *, net_plane):
            dest.write_text("{}")
            return {"frames": 5400, "netPlaneBearings": 18 if net_plane else 0}

        def render(scene, dest):
            (dest / "pixels").mkdir(parents=True)
            data = {
                "scene": trial.swoosh.sha(scene),
                "frames": 5400,
                "outputs": {"C1.mp4": "sample"},
            }
            (dest / "render.json").write_text(json.dumps(data))

        def evaluate(assets, dest, *, pixels, temporal_depth, experimental_endings):
            self.assertTrue(temporal_depth)
            self.assertEqual(pixels.name, "pixels")
            dest.mkdir()
            for name in [
                "optical.jsonl",
                "events.jsonl",
                "score.jsonl",
                "summary.json",
            ]:
                (dest / name).write_text("{}")
            (dest / "optical-raw.jsonl").write_text('{"candidates":[1]}\n')
            (dest / "ray-identity.jsonl").write_text('{"removedIds":[1]}\n')
            return {
                "inputs": {"C1.mp4": "sample"},
                "experimentalEndings": experimental_endings,
                "opticalSha256": trial.swoosh.sha(dest / "optical.jsonl"),
                "rayIdentity": {
                    "rawSha256": trial.swoosh.sha(dest / "optical-raw.jsonl"),
                    "auditSha256": trial.swoosh.sha(dest / "ray-identity.jsonl"),
                },
                "audioUsed": False,
                "scoreEligible": False,
                "simulated": True,
                "start": 0,
                "end": 180,
                "forecastSha256": trial.swoosh.sha(dest / "events.jsonl"),
                "scoreSha256": trial.swoosh.sha(dest / "score.jsonl"),
            }

        with (
            TemporaryDirectory() as tmp,
            patch.object(trial.plai_native_scene, "run", reconstruct),
            patch.object(trial.plai_quartet, "render", render),
            patch.object(trial.swoosh, "run", evaluate),
        ):
            root = Path(tmp)
            intake, video, model, marks, assets, out = (
                root / k for k in ("intake", "video", "model", "marks", "assets", "out")
            )
            video.write_text("masked")
            model.write_text("model")
            receipt = {**self.report, "maskedSha256": trial.swoosh.sha(video)}
            intake.write_text(json.dumps(receipt))
            marks.write_text(
                json.dumps(
                    {
                        "videoSha256": trial.swoosh.sha(video),
                        "appearanceSha256": trial.swoosh.sha(model),
                    }
                )
            )
            args = (intake, video, model, marks, assets)
            seal = trial.run(*args, out)
            self.assertFalse(seal["experimentalEndingsRequested"])
            self.assertFalse(seal["experimentalEndingsActive"])
            self.assertFalse(seal["netPlaneRequested"])
            self.assertEqual(seal["netPlaneBearings"], 0)
            extra = trial.run(
                *args, root / "extra", experimental_endings=True, net_plane=True
            )
            self.assertTrue(extra["netPlaneRequested"])
            self.assertEqual(extra["netPlaneBearings"], 18)
            self.assertTrue(extra["experimentalEndingsRequested"])
            self.assertTrue(extra["experimentalEndingsActive"])
            self.assertEqual(seal, json.loads((out / "seal.json").read_text()))
            for name in ("optical-raw.jsonl", "ray-identity.jsonl"):
                self.assertEqual(
                    seal["forecast"][name], trial.swoosh.sha(out / "forecast" / name)
                )
            self.assertNotEqual(
                seal["forecast"]["optical-raw.jsonl"], seal["forecast"]["optical.jsonl"]
            )
            self.assertEqual(
                set(out.iterdir()),
                {out / "seal.json", out / "scene.json", out / "forecast"},
            )
            with self.assertRaises(FileExistsError):
                trial.run(*args, out)

            def broken(*args, target, **kwargs):
                data = evaluate(*args, **kwargs)
                (args[1] / target).write_text("changed")
                return data

            for target in (
                "score.jsonl",
                "optical.jsonl",
                "optical-raw.jsonl",
                "ray-identity.jsonl",
            ):
                with (
                    self.subTest(target=target),
                    patch.object(trial.swoosh, "run", partial(broken, target=target)),
                    self.assertRaisesRegex(ValueError, "journal"),
                ):
                    trial.run(*args, root / "broken")
                self.assertFalse((root / "broken").exists())
