"""Synthetic fixtures only. No local or remote match footage is required."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swoosh500 import screen


def _court(i):
    w, h = screen.WIDTH, screen.HEIGHT
    frame = bytearray([60]) * (w*h)
    frame[27*w+16:27*w+81] = bytes([220])*65
    for y in range(30, 44):
        frame[y*w+16] = frame[y*w+80] = 220
    for x in (24, 58):
        for y in (16, 36):
            for j in range(6):
                a = (y+j)*w+x+4*(i%4)
                frame[a:a+3] = bytes([170])*3
    return bytes(frame)


def _encode_mp4(path, frames, *options):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", "96x54", "-r", "2", "-i", "pipe:0", "-threads", "1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", *options, str(path)],
                   input=b"".join(frames), check=True)


class ScreenTests(unittest.TestCase):
    def test_stratified_sampling(self):
        plan = screen.plan_windows(5400, 7)
        self.assertEqual(len(plan), 8)
        self.assertEqual(plan, screen.plan_windows(5400, 7))
        self.assertNotEqual(plan, screen.plan_windows(5400, 8))
        for i, (a, b) in enumerate(plan):
            self.assertTrue(i*675 <= a < b <= (i+1)*675)
            self.assertTrue(10 <= b-a <= 15)
        for duration in (.25, 12, 16, 46, 119.9):
            parts = screen.plan_windows(duration, 22)
            self.assertEqual(parts[0][0], 0)
            self.assertEqual(parts[-1][1], duration)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(parts, parts[1:])))
        for invalid in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(screen.ScreenError):
                screen.plan_windows(invalid)

    def test_camera_test_and_useful_short_clip(self):
        test = screen.classify([dict(start=0, end=7200, camera_test=True)])
        self.assertEqual(test[0]["kind"], "camera_test")
        short = screen.classify([dict(start=0, end=3.5, court=True, net=True, rallies=1)])
        self.assertEqual(short[0]["kind"], "rally")
        self.assertIn("contact", short[0]["tasks"])
        self.assertNotIn("winner", short[0])
        self.assertEqual(screen.classify([dict(start=0, end=7200)])[0]["kind"], "unknown")

    def test_warmup_and_two_games_with_gap(self):
        game = dict(court=True, net=True, pairs=True, serves=3, rallies=3, resets=2)
        decisions = screen.classify([
            dict(start=0, end=60, warmup=True),
            dict(start=60, end=120, **game),
            dict(start=120, end=125, freeze=True, **game),
            dict(start=125, end=220, **game),
        ])
        self.assertEqual([x["kind"] for x in decisions], ["warmup", "gameplay", "freeze", "gameplay"])
        self.assertEqual(decisions[1]["end"], 120)
        self.assertIn("review_gap", decisions[2]["tasks"])
        self.assertEqual(decisions[-1]["start"], 125)
        self.assertFalse(any("winner" in x or "match_id" in x for x in decisions))
        missing = screen.classify([dict(start=3, end=9, **game), dict(start=20, end=30, **game)])
        self.assertEqual(missing[1]["kind"], "unknown")
        with self.assertRaises(screen.ScreenError):
            screen.classify([dict(start=1, end=8), dict(start=7, end=9)])

    def test_technical_flags_and_secondary_tasks(self):
        for label in ("drill", "free_play", "other_sport", "empty_court", "replay",
                      "montage", "time_jump", "corrupt", "blur", "black"):
            with self.subTest(label=label):
                out = screen.classify([{"start": 2, "end": 5, label: True}])[0]
                self.assertEqual(label, out["kind"])
                self.assertTrue(out["tasks"])
                self.assertTrue(0 < out["confidence"] <= 1)

    def test_motion_needs_geometry_and_cannot_bridge_freeze(self):
        motion = [_court(i) for i in range(8)]
        bars = bytes((x//12)*32 for x in range(96))*54
        frames = [bars]*4 + motion + [_court(0)]*6 + motion[1:] + [bytes(screen.PIXELS)]*3
        windows = screen._segments([(i/2, i*500, f) for i, f in enumerate(frames)], 0, len(frames)/2)
        self.assertEqual([w["kind"] for w in screen.classify(windows)],
                         ["camera_test", "rally", "freeze", "rally", "black"])
        random_scene = dict(start=0, end=5, activity=True, pairs=True, bilateral_motion=True)
        self.assertEqual(screen.classify([random_scene])[0]["kind"], "unknown")
        missing = screen._segments([(0, 0, motion[0]), (.5, 500, motion[1]),
                                    (3, 3000, motion[2])], 0, 3.5)
        self.assertTrue(missing[1]["time_jump"])

    def test_sampling_audit(self):
        rows = [dict(kind="rally")]*60 + [dict(kind="black")]*4 + [dict(kind="unknown")]
        picked = screen.audit_sample(rows, seed=13)
        self.assertEqual(picked, screen.audit_sample(rows, seed=13))
        self.assertEqual(len(picked), 5)
        self.assertEqual({rows[i]["kind"] for i in picked}, {"rally", "black", "unknown"})

    def test_no_urls_or_playlists(self):
        with patch.object(screen, "_run") as run:
            for path in ("https://example.invalid/a.mp4", "file:///tmp/film", "pipe:0"):
                with self.assertRaisesRegex(screen.ScreenError, "local_file_required"):
                    screen.probe(path)
            run.assert_not_called()
        self.assertEqual(screen._INPUT[1], "file")
        self.assertNotIn("hls", screen._INPUT[-1])

    def test_probe_vfr_and_rotation(self):
        data = {"streams": [{"codec_type": "audio", "index": 0},
                            {"codec_type": "video", "index": 1, "codec_name": "h264",
                             "time_base": "1/1000", "start_pts": 20, "width": 640, "height": 360,
                             "side_data_list": [{"rotation": -90}]}],
                "format": {"duration": "90.5", "format_name": "mov"},
                "packets": [{"stream_index": 1, "duration": d} for d in [33, 33, 34, 52, 33, 34]]}
        with patch.object(screen, "_run", return_value=subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json.dumps(data).encode())):
            meta = screen.probe(Path(__file__))
        self.assertTrue(meta["vfr"] and meta["audio"])
        self.assertEqual((meta["rotation"], meta["start_pts"], meta["duration_s"]), (270, 20, 90.5))

    def test_expand_ambiguous_intervals_only_within_budget(self):
        with patch.object(screen, "probe", return_value={"duration_s": 7200}), \
             patch.object(screen, "_samples", side_effect=lambda p, m, a, b: [(a, 0, _court(0))]), \
             patch.object(screen, "_segments", side_effect=lambda s, a, b, *ctx: [dict(start=a, end=b)]):
            result = screen.screen_file(__file__, 42)
        self.assertEqual(len(result["metadata"]["windows"]), 10)
        self.assertAlmostEqual(result["metadata"]["sampled_seconds"], 120)
        self.assertEqual(result["intervals"][0]["start"], 0)
        self.assertEqual(result["intervals"][-1]["end"], 7200)
        self.assertTrue(all(x["kind"] == "unknown" for x in result["intervals"]))

    def test_all_windows_failed_and_decoder_unavailable_are_distinct(self):
        with patch.object(screen, "probe", return_value={"duration_s": 30}):
            with patch.object(screen, "_samples", side_effect=[
                    screen.ScreenError("decode_failed"), screen.ScreenError("missing_frames_or_pts")]):
                with self.assertRaisesRegex(screen.ScreenError, "^no_decodable_windows$"):
                    screen.screen_file(__file__)
            with patch.object(screen, "_samples", side_effect=screen.ScreenError("ffmpeg_unavailable")):
                with self.assertRaisesRegex(screen.ScreenError, "^ffmpeg_unavailable$"):
                    screen.screen_file(__file__)

    def test_freeze_detection_does_not_bridge_missing_samples(self):
        samples = [(t, int(t*100), _court(0)) for t in (0, .5, 3, 3.5)]
        windows = screen._segments(samples, 0, 4)
        self.assertEqual([x["kind"] for x in screen.classify(windows)],
                         ["unknown", "time_jump", "unknown"])
        frame = _court(0)
        self.assertTrue(screen._still(frame, bytes([frame[0]+2])+frame[1:]))
        self.assertFalse(screen._still(frame, bytes([frame[0]+30])+frame[1:]))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools unavailable")
    def test_encoded_freeze_across_window_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"two-games.mp4"
            moves = [0, 1, 2, 2, 3, 0, 1, 2]*2
            frames = [_court(i) for i in moves+[3]*6+moves]
            _encode_mp4(path, frames, "-crf", "30")
            # The 9.5 s seek leaves only three frozen samples on either side.
            out = screen.screen_file(path)
            self.assertEqual([(x["kind"], x["start"], x["end"]) for x in out["intervals"]],
                             [("gameplay", 0, 8), ("freeze", 8, 11), ("gameplay", 11, 19)])
            self.assertEqual(out["metadata"]["sampled_seconds"], 19)
            pts = [p for w in out["metadata"]["windows"] for p in w["pts"]]
            self.assertEqual(len(pts), len(frames))
            self.assertEqual(pts, sorted(set(pts)))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools unavailable")
    def test_corrupt_mp4_payload_with_intact_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"corrupt.mp4"
            _encode_mp4(path, [_court(i) for i in range(40)], "-g", "1", "-crf", "15")
            packets = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "packet=pos,size", "-of", "json", str(path)]))["packets"]
            payload = bytearray(path.read_bytes())

            def damage(rows):
                for packet in rows:
                    pos, size = int(packet["pos"]), int(packet["size"])
                    payload[pos:pos+size] = bytes(size)
                path.write_bytes(payload)

            damage(packets[-2:])
            out = screen.screen_file(path)
            self.assertEqual([x["kind"] for x in out["intervals"]], ["rally", "corrupt"])
            self.assertEqual(out["metadata"]["sampled_seconds"], 10)
            damage(packets)
            with self.assertRaisesRegex(screen.ScreenError, "^no_decodable_windows$"):
                screen.screen_file(path)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools unavailable")
    def test_local_lossless_clip_preserves_pts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"artificial.mkv"
            frames = [_court(i) for i in range(18)] + [bytes(screen.PIXELS)]*18
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                            "-s", "96x54", "-r", "2", "-i", "pipe:0", "-threads", "1",
                            "-c:v", "ffv1", str(path)], input=b"".join(frames), check=True)
            out = screen.screen_file(path)
            self.assertEqual([x["kind"] for x in out["intervals"]], ["rally", "black"])
            windows = out["metadata"]["windows"]
            self.assertLess(windows[0]["pts"][-1], windows[1]["pts"][0])
            self.assertEqual(out["metadata"]["sampled_seconds"], 18)
            self.assertNotIn(str(path), json.dumps(out))
            with self.assertRaisesRegex(screen.ScreenError, "unsupported_or_corrupt_media"):
                screen.probe(__file__)


if __name__ == "__main__":
    unittest.main()
