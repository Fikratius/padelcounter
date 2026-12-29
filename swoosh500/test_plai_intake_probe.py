"""Local tests only. No network or uploaded media required."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from . import plai_intake_probe as queue


CATALOG = json.loads((Path(__file__).parent/'kaggle/plai-ten-v2/catalog.json').read_text())


class TestReviewQueue(TestCase):
    def test_scope_and_wrap(self):
        days = len(CATALOG)-14
        rotated = [queue.selected(CATALOG, day) for day in range(days)]
        self.assertEqual(len(rotated), 34)
        self.assertEqual(set(rotated), set(CATALOG[14:]))
        self.assertFalse(set(rotated).intersection(CATALOG[:14]))
        self.assertEqual(queue.selected(CATALOG, days), queue.SOURCE)
        self.assertEqual(rotated[0], queue.SOURCE)
        for invalid in (CATALOG[:14], CATALOG+[CATALOG[9]], CATALOG+['not-a-video']):
            with self.assertRaises(ValueError):
                queue.selected(invalid, 0)

    def test_failure_does_not_publish_labels(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, 'eligible', return_value=True), \
                patch.object(queue, 'receive', return_value=False) as receive:
            root = Path(tmp)
            queue.main(root, CATALOG)
            self.assertEqual(receive.call_count, 2)
            self.assertEqual([p.name for p in root.iterdir()], ['intake.json'])
            report = json.loads((root/'intake.json').read_text())
            for key in ('training', 'downloaded', 'audioUsed', 'automaticLabels'):
                self.assertIs(report[key], False)
            self.assertNotIn('http', str(report))

    def test_notebook_payload(self):
        book = queue.notebook()
        cell, = book['cells']
        script = ''.join(cell['source'])
        compile(script, 'review', 'exec')
        self.assertIn('plai_visual.py', script)
        self.assertIn('plai_intake_probe.py', script)
        self.assertNotIn('plai_live_fit', script)
        self.assertNotIn('KAGGLE_KEY', script)
        self.assertEqual(cell['outputs'], [])

    def test_native_masks_and_pts_before_encoding(self):
        import av
        import cv2
        import numpy as np

        class Frame:
            def __init__(self, t):
                self.time = t

            def to_ndarray(self, format):
                return np.full((100,200,3), 185, np.uint8)

        class Recording:
            def __enter__(self):
                return self

            def __exit__(self,*args):
                return False

            def seek(self,tick,stream):
                self.start = tick * stream.time_base

            def decode(self, stream):
                yield Frame(self.start - 1)
                for i in range(481):
                    yield Frame(self.start+i/8)

        from types import SimpleNamespace
        source = Recording()
        stream = SimpleNamespace(time_base=.125, codec_context=SimpleNamespace())
        source.streams = SimpleNamespace(video=[stream])
        image = np.zeros((54,96,3),np.uint8)

        def resize(array,size,interpolation):
            self.assertFalse(array[:28,:70].any())
            self.assertFalse(array[:15,130:].any())
            self.assertTrue((array[50:]==185).all())
            return image

        with tempfile.TemporaryDirectory() as tmp, patch.object(av, 'open') as opener, \
                patch.object(cv2, 'resize', side_effect=resize):
            opener.side_effect = [source, opener.return_value]
            out = opener.return_value.__enter__.return_value
            target = Path(tmp)/'sample.mp4'
            clips = queue.review_samples(Path('source.mp4'), 1000, target)
            self.assertEqual([clip['start'] for clip in clips], [200,480,760])
            self.assertEqual([clip['firstFrame'] for clip in clips], [0,480,960])
            self.assertEqual(clips[1]['ptsMs'], list(range(480000,540000,125)))
            out.add_stream.assert_called_once_with('libx264', rate=8)
            self.assertEqual(out.add_stream.return_value.encode.call_count,1441)

    def test_skip_bad_duration_and_decode_error_before_valid_clip(self):
        from contextlib import ExitStack
        def write_sample(video, seconds, movie, *, continuous):
            self.assertTrue(continuous)
            movie.write_bytes(b'onlymasked')
            return [dict(firstFrame=0, start=158, ptsMs=list(range(158000,458000,125)))]
        with ExitStack() as stack:
            root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(queue, 'eligible', side_effect=[False,True,True]))
            stack.enter_context(patch.object(queue, 'receive', return_value=True))
            stack.enter_context(patch.object(queue, 'silent_copy'))
            stack.enter_context(patch.object(queue, 'inspect',side_effect=[
                ValueError("hidden source address"),dict(seconds=790)]))
            stack.enter_context(patch.object(queue, 'review_samples',side_effect=write_sample))
            queue.main(root,CATALOG)
            data=json.loads((root/'intake.json').read_bytes())
            self.assertEqual(data['maskedSamples'],2400)
            self.assertEqual([a['status'] for a in data['attempts']],['duration','invalid_media','sampled'])
            self.assertEqual(data['source'],queue.selected(CATALOG,data['day']+2))
            self.assertNotIn('hidden source address',str(data))
            self.assertEqual((root/('court'+data['source']+'.mp4')).read_bytes(),b'onlymasked')

    def test_no_video_download_when_entire_batch_is_short(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue,'run',return_value=b'200') as check, \
                patch.object(queue,'receive') as fetch:
            queue.main(Path(tmp), CATALOG)
            self.assertEqual(check.call_count,8)
            fetch.assert_not_called()
            self.assertFalse(json.loads((Path(tmp)/'intake.json').read_bytes())['downloaded'])
