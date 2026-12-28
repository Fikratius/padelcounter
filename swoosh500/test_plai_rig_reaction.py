"""Small player-stream fixtures. No real clips, fitted weights or outcome files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import plai_rig_reaction as reaction


class Reactions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fixture(self, fps=30, swap=False, visible=True, n=105, drop=None, invalid=False):
        path = self.root/'input.jsonl'
        start = 594.032019
        with path.open('w') as f:
            print(json.dumps(dict(schema='swoosh-rays-v1',clockId='twin-pixels',
                                  fps=fps,start=start,matchId='test-'+str(fps))), file=f)
            for i in range(n*(fps//5)):
                if drop == i:
                    continue
                t = start+i/fps
                frame = dict(t=t,readyAt=t+.2,candidates=[])
                if i%(fps//5)==0:
                    k = i//(fps//5)
                    a = 2+.03*k
                    coords = [(a,4.), (7.,15.)]
                    row = [dict(xy=[x,20-y if swap else y],side=(1 if y>10 else -1)*(-1 if swap else 1),
                                observed=visible) for x,y in coords]
                    frame['players'] = dict(t=t,readyAt=t+.2,players=row)
                    if invalid:
                        row[0]['outcome'] = 'near'
                print(json.dumps(frame),file=f)
        return path

    def test_clock_preserved_and_identical_features(self):
        a = reaction.features(self.fixture(30))
        b = reaction.features(self.fixture(50))
        for x,y in zip(a,b):
            np.testing.assert_allclose(x,y)
        self.assertEqual(a[0][0],594.032019+5)
        self.assertAlmostEqual(a[1][0]-a[0][0],2.6)
        self.assertEqual((a[2].shape[1],a[3].shape[1]),(384,44))

    def test_swap_preserves_timing_and_reverses_side_contrast(self):
        a = reaction.features(self.fixture())
        b = reaction.features(self.fixture(swap=True))
        np.testing.assert_allclose(a[2],b[2],atol=1e-6)
        np.testing.assert_allclose(a[3],-b[3],atol=1e-6)
        self.assertGreater(abs(a[3]).max(),0.)

    def test_missing_packet_wrong_header_or_added_fields_rejected(self):
        for args in (dict(drop=3),dict(drop=6),dict(fps=25),dict(invalid=True)):
            with self.assertRaises(ValueError):
                reaction.features(self.fixture(**args))
        with self.assertRaises(ValueError):
            reaction.features(self.fixture(),train_id='unexpected')

    @staticmethod
    def dense(model, stream):
        t, at, _, _ = stream
        p = np.zeros_like(t)
        p[18] = .8
        return t, at, p, np.full_like(t,.75)

    def test_output_uses_actual_ticks_and_release_time(self):
        with patch.object(reaction.base,'dense',self.dense):
            for fps in (30,50):
                row, = reaction.detect(None,self.fixture(fps))
                self.assertEqual(row['t'],594.032019+9)
                self.assertAlmostEqual(row['availableAt']-row['t'],4.2)
                self.assertEqual((row['side'],row['nearProbability'],row['p']),('near',.75,.8))
                self.assertFalse(row['scoreEligible'])
                self.assertEqual(list(reaction.detect(None,self.fixture(fps,visible=False))), [])
                self.assertEqual(list(reaction.detect(None,self.fixture(fps,n=60))), [])

    def test_training_rejects_unverified_files(self):
        for part,ident,begin in reaction.base.TRAIN:
            directory = self.root/part/f'rig-{ident}-{begin}'
            directory.mkdir(parents=True)
            (directory/'optical.jsonl').touch()
            labels = self.root/'train'
            labels.mkdir(exist_ok=True)
            (labels/f'456242{ident}.json').touch()
        with self.assertRaisesRegex(ValueError,'archived'):
            reaction.train(self.root)


if __name__ == '__main__':
    unittest.main()
