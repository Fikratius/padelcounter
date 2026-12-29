"""Mock driver and file protocol tests. No physical measurements or match labels."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np

from .physical_stream import (
    CAMERAS,
    HEIGHT,
    PERIOD,
    WIDTH,
    FrameSet,
    inspect_capture,
    live_capture,
    open_capture,
    pack,
)


def calibration(i):
    return {
        "schema": "swoosh-camera-v1",
        "id": CAMERAS[i],
        "serial": f"MOCK-{i}",
        "width": WIDTH,
        "height": HEIGHT,
    }


def group(i):
    t = tuple(800_000_000_000 + i * PERIOD + c * 200_000 for c in range(4))
    return FrameSet(
        t,
        tuple(v + 8_000_000 for v in t),
        tuple(np.full((HEIGHT, WIDTH), 10 * i + c, np.uint8) for c in range(4)),
    )


class PhysicalStreamTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.lenses = [calibration(i) for i in range(4)]
        self.a = group(0)
        self.b = group(1)

    def record(self):
        for j, cam in enumerate(CAMERAS):
            (self.root / f"{cam}.raw8").write_bytes(
                self.a.images[j].tobytes() + self.b.images[j].tobytes()
            )
            (self.root / f"{cam}.calibration.json").write_text(
                json.dumps(self.lenses[j])
            )
            rows = [
                {
                    "frame": i,
                    "capture_ns": g.capture_ns[j],
                    "arrival_ns": g.arrival_ns[j],
                }
                for i, g in enumerate([self.a, self.b])
            ]
            (self.root / f"{cam}.timestamps.json").write_text(json.dumps(rows))

    def movie(self, rate=50, n=2, audio=False):
        raw = self.root / "C1.raw8"
        raw.unlink()
        with av.open(str(raw.with_suffix(".mkv")), "w") as f:
            stream = f.add_stream("ffv1", rate=rate)
            stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "gray"
            if audio:
                f.add_stream("pcm_s16le", rate=8000)
            for i in range(n):
                frame = av.VideoFrame.from_ndarray(self.a.images[0] + i, format="gray")
                f.mux(stream.encode(frame))
            f.mux(stream.encode())

    def test_live_provider_consumes_one_trigger_with_no_lookahead(self):
        def source():
            yield self.a
            raise AssertionError("Unrequested second trigger")

        live = live_capture(self.lenses, source())
        self.assertFalse(live.report["scoreCertified"])
        self.assertIs(next(live.frames()), self.a)
        with self.assertRaises(ValueError):
            list(live_capture(self.lenses, []).frames())
        with self.assertRaises(ValueError):
            live_capture(self.lenses[::-1], [self.a])

    def test_rejects_bad_live_stamps_and_buffers(self):
        for b in [
            replace(self.b, capture_ns=self.b.capture_ns[:3]),
            replace(self.b, arrival_ns=self.a.arrival_ns),
            replace(
                self.b,
                capture_ns=self.b.capture_ns[:3] + (self.b.capture_ns[0] + 1_000_000,),
            ),
            replace(self.b, images=self.b.images[:3]),
            replace(self.b, images=4 * (self.b.images[0],)),
            replace(
                self.b,
                images=self.b.images[:3] + (np.zeros((HEIGHT, WIDTH, 3), np.uint8),),
            ),
            group(2),
            self.a,
        ]:
            with self.assertRaises(ValueError):
                list(live_capture(self.lenses, [self.a, b]).frames())

    def test_raw_preserves_clock_and_lens_order_and_detects_tampering(self):
        self.record()
        report = pack(self.root, "mock")
        self.assertEqual(report["maxSkewNs"], 600_000)
        self.assertEqual(report["decodedQuartets"], 2)
        self.assertFalse(
            report["syncCertified"]
            or report["trainingEligible"]
            or report["calibrationCertified"]
        )
        capture = open_capture(self.root)
        one, two = capture.frames()
        self.assertEqual(one.capture_ns, self.a.capture_ns)
        self.assertEqual(two.arrival_ns, self.b.arrival_ns)
        self.assertEqual([int(q[0, 0]) for q in two.images], [10, 11, 12, 13])
        with self.assertRaises(ValueError):
            pack(self.root, "other")
        (self.root / "C1.raw8").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            open_capture(self.root)

    def test_decoded_pts_count_and_single_track(self):
        self.record()
        self.movie()
        self.assertEqual(pack(self.root, "mock")["decodedQuartets"], 2)
        self.assertEqual(inspect_capture(self.root)["source"], "physical")
        for options in ({"n": 1}, {"n": 3}, {"rate": 25}, {"audio": True}):
            self.record()
            (self.root / "capture.json").unlink(missing_ok=True)
            self.movie(**options)
            with self.assertRaises(ValueError):
                pack(self.root, "mock")
            self.assertFalse((self.root / "capture.json").exists())

    def test_refuses_extra_metadata_duplicates_and_bad_sidecars(self):
        self.record()
        unwanted = self.root / "truth.json"
        unwanted.write_text("{}")
        with self.assertRaises(ValueError):
            pack(self.root, "mock")
        unwanted.unlink()
        (self.root / "C3.raw8").write_bytes((self.root / "C1.raw8").read_bytes())
        with self.assertRaises(ValueError):
            pack(self.root, "mock")
        self.record()
        path = self.root / "C2.timestamps.json"
        records = json.loads(path.read_bytes())
        records[0]["winner"] = "unknown"
        path.write_text(json.dumps(records))
        with self.assertRaises(ValueError):
            pack(self.root, "mock")
        self.assertFalse((self.root / "capture.json").exists())
