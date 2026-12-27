"""Exercise the private daily job through both sealed forecasts. No cloud requests."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmark.plai_blind.replay import sha
from benchmark.plai_flow import test_flow
from benchmark.plai_review import audit
from . import plai_silent as cycle


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires FFmpeg')
class Cycle(unittest.TestCase):
    def test_full_cohort_replay_before_review_and_fallback(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            src, out = root/'input', root/'output'
            src.mkdir()
            # Different motion periods on each side of the split.
            def data(i):
                t = np.arange(90*6-1) % (48+i*6)
                return np.column_stack((40*(t<26), 24*(t<26))).astype(float)
            for source in cycle.TRAIN:
                (src/(cycle.VK+source+'.mp4')).write_bytes(source.encode())
            # Extend a masked test clip to 90s. No external recording or sound.
            import subprocess
            video = src/(cycle.VK+cycle.TEST+'.mp4')
            fixture = test_flow.Video().fixture(root,True)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-stream_loop','2','-i',str(fixture),
                            '-map','0:v:0','-an','-c:v','mpeg4','-q:v','2',str(video)],check=True)
            pins = {k:(sha(src/(cycle.VK+k+'.mp4')),90,0) for k in cycle.PINS}
            observed = []
            def motion(path, seconds, expected, skip=0, exclude=None):
                identity = path.stem.split('_')[-1]
                self.assertEqual(sha(path), expected)
                observed.append(identity)
                self.assertEqual(exclude,None if identity==cycle.TEST else sha(video))
                if identity==cycle.TEST:
                    self.assertTrue((out/'boundaries.json').is_file())
                    # Use the genuine masked video stream for evaluation.
                    return original(path, seconds, expected)
                return data(cycle.TRAIN.index(identity)), expected
            original = cycle.motion.extract
            def review(path, duration):
                self.assertEqual(path,video)
                for method in ('plai-motion-hmm-v1','plai-spatial-burst-v1'):
                    doc = json.loads((out/(method+'.json')).read_bytes())
                    self.assertTrue(doc['overlayMasked'])
                    self.assertFalse(doc['audioUsed'] or doc['referenceProvided'])
                    self.assertEqual(doc['samples'], 540)
                return np.zeros((180,audit.H,audit.W),np.uint8)
            with patch.object(cycle,'PINS',pins), patch.object(cycle,'fetch',return_value=None) as fetch, \
                    patch.object(cycle.motion,'extract',side_effect=motion), patch.object(cycle,'log'), \
                    patch.object(audit,'DURATION',90), patch.object(audit,'crops',side_effect=review) as crops:
                report = cycle.run(src,out,4,refresh=True)
                self.assertEqual(observed, [*cycle.TRAIN,cycle.TEST])
                self.assertEqual(fetch.call_args.args[0],cycle.TRAIN[-1])
                self.assertEqual(set(report['sources'].values()),{'Ten V3'})
                self.assertFalse(report['refreshed'] or report['promoted'])
                self.assertEqual(json.loads((out/'summary.json').read_bytes()),report)
                self.assertEqual(set(report['review']),set(report['blind']))
                for method, summary in report['blind'].items():
                    self.assertEqual(sha(out/(method+'.json')),summary['sha256'])
                self.assertFalse(list(out.rglob('*.mp4')))
                with self.assertRaises(FileExistsError):
                    cycle.run(src,out,4,refresh=True)
                crops.assert_called_once()
                fetch.assert_called_once()
