"""No network, real data, scores or cloud credentials required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import plai_cpu_series as s


class Series(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_default_offline(self):
        out = io.StringIO()
        with patch.object(sys,'argv',['plan']), redirect_stdout(out), patch.object(s.subprocess,'run') as proc:
            s.main()
            proc.assert_not_called()
        self.assertFalse(json.loads(out.getvalue())['submitted'])

    def test_unknown_input_stops_before_retry(self):
        with patch.object(s.subprocess,'run') as proc:
            with self.assertRaisesRegex(ValueError,'opt-in'):
                s.source_file(self.root,s.TRAIN,False)
            path = self.root/(s.TRAIN+'.mp4')
            path.write_bytes(b'untrusted')
            with self.assertRaisesRegex(ValueError,'changed original'):
                s.source_file(self.root,s.TRAIN,True)
            proc.assert_not_called()

    def test_no_duplicate_download(self):
        path = self.root/(s.TRAIN+'.mp4')
        payload = b'fixture only'
        def fetched(cmd,**options):
            Path(cmd[cmd.index('-o')+1]).write_bytes(payload)
            return s.subprocess.CompletedProcess(cmd,0)
        with patch.object(s.subprocess,'run',side_effect=fetched) as proc, patch.dict(s.PINS,
                {s.TRAIN:s.hashlib.sha256(payload).hexdigest()}):
            with s.locked(self.root) as root:
                self.assertEqual(s.source_file(root,s.TRAIN,True),path)
                self.assertEqual(s.source_file(root,s.TRAIN,True),path)
                self.assertEqual(path.stat().st_mode & 0o777,0o600)
                self.assertEqual(proc.call_count,1)

    def test_blind_seal_reused_then_corruption_rejected(self):
        pred = dict(overlayMasked=True,referenceProvided=False,method='wpt-motion-on-plai-v1',
                    videoSha256=s.PINS[s.TEST],points=[],samples=12,duration=2.,cuts=[],
                    projectedFromZero=dict(pointCount=0))
        with patch('benchmark.plai_blind.replay.replay',return_value=pred) as play:
            first = s.blind(None,self.root,s.TEST)
            self.assertEqual(s.blind(None,self.root,s.TEST),first)
            next(self.root.glob('*.json')).write_bytes(b'edited')
            with self.assertRaisesRegex(ValueError,'changed forecast'):
                s.blind(None,self.root,s.TEST)
            self.assertEqual(play.call_count,1)

    def test_all_models_frozen_before_test(self):
        rng = np.random.default_rng(5)
        samples = rng.integers(0,30,(720*6,2)).astype(float)
        def extract(path, *args, **kwargs):
            if path==s.TEST:
                self.assertEqual(len(list(self.root.glob('*.npz'))),3)
                return samples[::-1],s.PINS[s.TEST]
            self.assertEqual(kwargs['skip'],60)
            return samples,s.PINS[s.TRAIN]
        with patch.object(s,'source_file',side_effect=lambda root,source,fetch:source), \
                patch('benchmark.plai_crossfit.motion.extract',side_effect=extract):
            results = s.learn(self.root,False)
            self.assertEqual(len(results['checkpoints']),3)
            self.assertFalse(results['scoreEligible'])
            self.assertEqual(results,s.learn(self.root,False))
