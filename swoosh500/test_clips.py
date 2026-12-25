"""Synthetic, local-only checks for screening → private review → labels."""
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from swoosh500 import catalog, clips, reviews, screen


def _timeline(path):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=time_base:frame=pts", "-of", "json", str(path)]))
    return Fraction(data["streams"][0]["time_base"]), [f["pts"] for f in data["frames"]]


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools unavailable")
class PrivateClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.path = Path(work.name)/"synthetic.mp4"
        # Two different frame spacings, nonzero stream start and a cut
        # inside a GOP. Neither FPS division nor resetting source PTS works.
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=20:d=16",
            "-vf", "select='not(eq(mod(n,4),1))',setpts=PTS+3/TB", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-threads", "1", str(cls.path)], check=True)
        cls.result = screen.screen_file(cls.path, seed=0)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.media = Path(work.name)/"media"
        self.db = catalog.connect(":memory:")
        self.addCleanup(self.db.close)
        reviews.init(self.db)
        sid = catalog.add_source(self.db, "file:fixture")
        catalog.ingest_page(self.db, sid, [
            dict(id="fixture", version="1", asset=self.path.name, split="train",
                 sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                 rights=dict(process=True, training=True, public=True))])
        self.record = self.db.execute("SELECT * FROM recordings").fetchone()

    def propose(self, result=None, **kwargs):
        return clips.propose(self.db, self.record, self.path,
                             result or self.result, self.media, **kwargs)

    def test_private_vfr_clip_and_retries(self):
        self.assertTrue(self.result["metadata"]["vfr"])
        tid, = self.propose()
        with patch.object(clips, "_encode", side_effect=AssertionError):
            self.assertEqual(self.propose(), [tid])
        self.assertIsNone(reviews.task(self.db, "guest"))
        self.assertIsNone(reviews.task(self.db, "guest", tid))
        self.assertIsNone(reviews.media_path(self.db, tid))
        with self.assertRaises(LookupError):
            reviews.answer(self.db, "guest", tid, {"answer": "point"})
        task = reviews.task(self.db, "owner", owner=True)
        self.assertEqual((task["id"], task["question"]), (tid, "outcome"))
        derivative = self.media/reviews.media_path(self.db, tid, owner=True)
        self.assertEqual(derivative.stem, hashlib.sha256(derivative.read_bytes()).hexdigest())
        self.assertEqual(derivative.stat().st_mode & 0o077, 0)
        tb, source = _timeline(self.path)
        self.assertEqual(tb, Fraction(*task["time_base"]))
        self.assertGreater(source[0], 0)
        i = source.index(task["pts"][0])
        self.assertGreater(i, 0)
        self.assertEqual(task["pts"], source[i:i+len(task["pts"])])
        clock, output = _timeline(derivative)
        self.assertEqual(task["media_times"], [float(t*clock) for t in output])
        self.assertEqual(task["media_times"], [float((t-source[i])*tb) for t in task["pts"]])
        self.assertLess(task["media_times"][-1], 12)
        self.assertGreater(len({b-a for a, b in zip(output, output[1:])}), 1)

    def test_missing_last_decoded_frame_rejects_clip(self):
        run = screen._run

        def drop_last(cmd, error):
            proc = run(cmd, error)
            if error == "clip_probe_failed":
                probe = json.loads(proc.stdout)
                probe["frames"].pop()
                proc.stdout = json.dumps(probe).encode()
            return proc

        with patch.object(screen, "_run", side_effect=drop_last):
            with self.assertRaisesRegex(screen.ScreenError, "clip_timeline_mismatch"):
                self.propose()
        self.assertEqual(list(self.media.iterdir()), [])
        self.assertEqual(reviews.stats(self.db)["tasks"], 0)

    def test_first_discrepancy_wins_and_prediction_stays_blind(self):
        control, = self.propose()
        result = dict(self.result, anomalies=[
            dict(question="net", time_s=12),
            dict(question="serve", time_s=1.5, model_version="synthetic", probability=.23)])
        tid, = self.propose(result)
        self.assertEqual(self.propose(result), [tid])
        task = reviews.task(self.db, "owner", owner=True)
        self.assertEqual((task["id"], task["question"]), (tid, "serve"))
        self.assertNotIn("prediction", task)
        self.assertNotIn("model_version", task)
        pred = self.db.execute("SELECT prediction FROM review_predictions WHERE task_id=?", (tid,))
        self.assertEqual(json.loads(pred.fetchone()[0]), {"probability": .23})
        ref = task["pts"][task["reference_frame"]]
        self.assertEqual(ref * Fraction(*task["time_base"]), Fraction(9, 2))
        reviews.answer(self.db, "owner", tid, dict(answer="yes"), owner=True)
        reviews.adjudicate(self.db, tid, dict(answer="yes"))
        label, = reviews.export_dataset(self.db)["labels"]
        self.assertEqual((label["task_id"], label["pts"], label["target"]), (tid, ref, "events"))
        self.assertEqual(reviews.task(self.db, "owner", owner=True)["id"], control)
        later, = self.propose(dict(self.result, anomalies=result["anomalies"][:1]))
        self.assertEqual(reviews.task(self.db, "owner", later, owner=True)["question"], "net")

    def test_rights_and_non_playable_intervals(self):
        with patch.object(clips, "_encode", side_effect=AssertionError):
            frozen = screen.classify([dict(start=0, end=16, freeze=True)])
            self.assertEqual(self.propose(dict(self.result, intervals=frozen)), [])
            with self.assertRaises(ValueError):
                self.propose(question="winner")
            for split in ("test", "unassigned"):
                self.db.execute("UPDATE recordings SET split=?", (split,))
                self.record = self.db.execute("SELECT * FROM recordings").fetchone()
                self.assertEqual(self.propose(), [])
            self.db.execute("UPDATE recordings SET split='train'")
            self.record = self.db.execute("SELECT * FROM recordings").fetchone()
            self.db.execute("UPDATE recordings SET process=0")
            self.assertEqual(self.propose(), [])
        self.assertFalse(self.media.exists())

    def test_explicit_questions_in_validation_do_not_enter_training(self):
        self.db.execute("UPDATE recordings SET split='val'")
        self.record = self.db.execute("SELECT * FROM recordings").fetchone()
        for question in ("serve", "net"):
            tid, = self.propose(question=question)
            self.assertEqual(reviews.task(self.db, "owner", tid, owner=True)["question"], question)
            reviews.adjudicate(self.db, tid, dict(answer="no"))
        self.assertEqual(reviews.export_dataset(self.db)["labels"], [])
        self.assertEqual(len(list(reviews._confirmed(self.db, "val"))), 2)

    def test_revocation_during_transcode_leaves_no_task_or_media(self):
        encode = clips._encode

        def revoke(*args):
            output = encode(*args)
            with self.db:
                self.db.execute("UPDATE recordings SET process=0")
            return output

        with patch.object(clips, "_encode", side_effect=revoke):
            self.assertEqual(self.propose(), [])
        self.assertEqual(list(self.media.iterdir()), [])
        self.assertEqual(reviews.stats(self.db)["tasks"], 0)

    def test_failed_install_rolls_back_registration(self):
        with patch.object(clips.os, "link", side_effect=FileExistsError):
            with self.assertRaisesRegex(screen.ScreenError, "clip_path_conflict"):
                self.propose()
        self.assertEqual(list(self.media.iterdir()), [])
        self.assertEqual(reviews.stats(self.db)["tasks"], 0)


if __name__ == "__main__":
    unittest.main()
