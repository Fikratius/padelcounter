import tempfile
from pathlib import Path
from unittest import TestCase

from .plai_native_review import build, downsample
from .plai_native_scene import frames
from .test_plai_intake_probe import CATALOG


class Native(TestCase):
    def test_one_shot_payload_is_bounded_and_distinct_from_daily(self):
        report = dict(
            seconds=790,
            source=CATALOG[-1],
            videoSha256="2" * 64,
            downloaded=True,
            audioUsed=False,
        )
        book = build(report)
        code = "".join(book["cells"][0]["source"])
        compile(code, "job", "exec")
        runner = next(x for x in code.splitlines() if x.strip().startswith("runner="))
        self.assertIn("plai_native_review import run", runner)
        self.assertIn(report["videoSha256"], runner)
        for invalid in [
            dict(source=CATALOG[0]),
            dict(videoSha256="x" * 64),
            dict(seconds=1400),
            dict(audioUsed=True),
        ]:
            with self.assertRaises(ValueError):
                build({**report, **invalid})

    def test_missing_masks_or_frame_rejected(self):
        import av
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            movie = Path(tmp) / "test.mp4"
            for missing, gap in [(False, False), (False, True), (True, False)]:
                with av.open(str(movie), "w") as out:
                    stream = out.add_stream("libx264", rate=30)
                    stream.width, stream.height = 960, 540
                    for i in range(4):
                        raw = np.full((540, 960, 3), 190, dtype=np.uint8)
                        raw[:160, :344] = 0
                        if not missing:
                            raw[:96, 616:] = 0
                        f = av.VideoFrame.from_ndarray(raw, format="bgr24")
                        f.pts = i + (1 if gap and i > 1 else 0)
                        for packet in stream.encode(f):
                            out.mux(packet)
                    for packet in stream.encode():
                        out.mux(packet)
                if not (missing or gap):
                    self.assertEqual(len(list(frames(movie))), 4)
                else:
                    with self.assertRaises(ValueError):
                        list(frames(movie))

    def test_redaction_masks_all_planes_and_preserves_source(self):
        import av
        import numpy as np

        raw = np.full((1080, 1920, 3), [20, 120, 190], dtype=np.uint8)
        original = av.VideoFrame.from_ndarray(raw, format="bgr24")
        q = downsample(original)
        px = q.to_ndarray(format="bgr24")
        self.assertTrue(np.array_equal(original.to_ndarray(format="bgr24"), raw))
        self.assertLess(px[:153, :337].max(), 3)
        self.assertLess(px[:83, 623:].max(), 3)
        self.assertGreater(px[230:, 300:500].mean(), 80)
        self.assertEqual((q.width, q.height), (960, 540))
