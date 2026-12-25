"""All generated recordings and sheets live in a temporary private directory."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from .intake import ROOT, intake, parse_roi, private_path

MEDIA = (all(shutil.which(n) for n in ("ffmpeg", "ffprobe"))
         and all(importlib.util.find_spec(n) for n in ("av", "PIL")))


class Paths(unittest.TestCase):
    def test_private_only(self):
        with self.assertRaises(ValueError):
            private_path(ROOT/"benchmark"/"new-output")
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            (d/"link").symlink_to(ROOT, target_is_directory=True)
            with self.assertRaises(ValueError):
                private_path(d/"link"/"new-output")
            (d/".git").mkdir()
            with self.assertRaises(ValueError):
                private_path(d/"exports")

    def test_crop(self):
        self.assertEqual(parse_roi("0.5,0,.5,.25"), (.5, 0, .5, .25))
        for spec in ("-1,0,1,1", ".9,0,.2,.3", "0,0,0,.2", "nan,1,.1,.1", "0,0"):
            with self.assertRaises(ValueError):
                parse_roi(spec)


@unittest.skipUnless(MEDIA, "requires FFmpeg, PyAV, Pillow")
class Media(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)

    def generate(self, name, source="testsrc2=size=320x180:rate=25:duration=2", *options):
        path = self.d/name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", source,
                        *options, "-an", "-c:v", "mpeg4", "-g", "10", "-threads", "1", str(path)],
                       check=True, timeout=20)
        return path

    def test_mp4_duplicate_and_report(self):
        from PIL import Image
        src = self.generate("match.mp4")
        duplicate = self.d/"copy.MP4"
        shutil.copyfile(src, duplicate)
        out = self.d/"private"
        intake([src, duplicate], out, tiles=5)
        report = json.loads((out/"manifest.json").read_text())
        item, other = report["files"]
        self.assertFalse(report["scoreEligible"] or report["trainingEligible"])
        self.assertEqual(item["sha256"], hashlib.sha256(src.read_bytes()).hexdigest())
        self.assertEqual((other["status"], other["duplicate_of"]), ("duplicate", 1))
        self.assertEqual(item["status"], "visual_review")
        self.assertEqual(item["clock"]["checked_frames"], 50)
        self.assertEqual(item["clock"]["mode"], "full")
        self.assertEqual(len(item["samples"]), 5)
        self.assertEqual(len(list(out.glob("*.jpg"))), 2)
        self.assertEqual(out.stat().st_mode & 0o077, 0)
        for file in item["sheets"].values():
            self.assertEqual((out/file).stat().st_mode & 0o077, 0)
            with Image.open(out/file) as sheet:
                sheet.verify()
        later = intake([duplicate], self.d/"again", against=out/"manifest.json")
        self.assertEqual(later["files"][0]["duplicate_of"], "previous")
        self.assertFalse(list((self.d/"again").glob("*.jpg")))
        with self.assertRaises(FileExistsError):
            intake([src], out)

    def test_sampled_and_full_mov(self):
        src = self.generate("long.MOV", "testsrc2=size=160x90:rate=5:duration=123")
        sample = intake([src], self.d/"preview", tiles=4)["files"][0]
        clock = sample["clock"]
        self.assertEqual(clock["mode"], "sampled")
        self.assertLessEqual(clock["checked_frames"], 4*8)
        self.assertEqual(len(clock["windows"]), 4)
        stamps = [x["seconds"] for x in sample["samples"]]
        self.assertEqual(stamps, sorted(set(stamps)))
        self.assertGreater(stamps[-1], 122)
        scan = intake([src], self.d/"scan", tiles=4, full=True)["files"][0]
        self.assertEqual(scan["clock"]["checked_frames"], 615)
        self.assertEqual(scan["sha256"], sample["sha256"])
        self.assertEqual(scan["samples"], sample["samples"])

    def test_timing_break(self):
        src = self.generate("gap.mov", "testsrc2=size=160x90:rate=25:duration=2",
                            "-vf", "setpts=PTS+gte(T\\,1)/TB", "-fps_mode", "vfr")
        item = intake([src], self.d/"gap", tiles=4)["files"][0]
        self.assertEqual(item["status"], "technical_review")
        self.assertEqual(item["clock"]["gaps"], 1)
        self.assertIn("time_gaps", item["flags"])

    def test_bad_file_does_not_skip_next(self):
        bad = self.d/"corrupt.mp4"
        bad.write_bytes(b"not a recording")
        black = self.generate("black.mov", "color=black:size=160x120:rate=10:duration=1")
        link = self.d/"symlink.mov"
        link.symlink_to(black)
        items = intake([bad, link, black], self.d/"checks", tiles=3)["files"]
        self.assertEqual([i["status"] for i in items], ["rejected", "rejected", "technical_review"])
        self.assertIn("dark_samples", items[2]["flags"])
        self.assertIn("unsupported_end_camera_aspect", items[2]["flags"])
        self.assertNotIn("sheets", items[0])
