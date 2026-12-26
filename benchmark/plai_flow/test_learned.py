"""Synthetic segmentation controls only."""
import shutil
import tempfile
from pathlib import Path
import unittest

import numpy as np

from . import learned, test_flow
from .__main__ import replay_pair, replay, sha


def sequence(repeats):
    return np.tile(np.repeat([[0.,0.],[42.,20.]],24,axis=0),(repeats,1))


class Learned(unittest.TestCase):
    def test_frozen_model_no_cut_or_tail_completion(self):
        model = learned.fit({'152':sequence(8),'150':sequence(5)})
        frozen = learned.fingerprint(model)
        x = sequence(3)
        x[85] = np.nan
        windows,tail = learned.segment(model,x,[])
        self.assertEqual(windows,[(25,48,0)])
        self.assertTrue(tail)
        self.assertEqual(learned.fingerprint(model),frozen)

    def test_no_eval_training(self):
        with self.assertRaises(ValueError):
            learned.fit({'456242219':sequence(3)})
        with self.assertRaises(ValueError):
            learned.fit({'152':np.zeros((120,2))})

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
    def test_pair_matches_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = test_flow.Video().fixture(Path(folder),False)
            rules = dict(format='golden',setsToWin=2)
            parts = {'152':sequence(5)}
            test = sequence(4)[:179]
            first, second = replay_pair(path,rules,sha(path),parts,test)
            self.assertEqual(first,replay(path,rules,sha(path)))
            self.assertEqual(second['maskedPixelSha256'],first['maskedPixelSha256'])
            self.assertEqual(len(second['points']),3)
            self.assertFalse(second['audioUsed'] or second['scoreCertified'])
            self.assertEqual(second['boundaryModelSha256'],learned.fingerprint(learned.fit(parts)))
