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
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, 'receive', return_value=False):
            root = Path(tmp)
            queue.main(root, CATALOG)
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
