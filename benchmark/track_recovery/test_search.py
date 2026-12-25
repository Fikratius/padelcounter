import json
import unittest
from pathlib import Path

import numpy as np

from .model import SearchCentres
from .replay import replay
from .train import windows, sha

DIR = Path(__file__).parent
CAMERA = dict(fps=30, width=1920, height=1080)


def sample(t):
    return dict(frame=t, trackId=1, xy=[480+t*3, 450+t*4], observed=True)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = SearchCentres()
        self.obs = [sample(t) for t in range(8)]

    def test_advisory_only(self):
        hints = self.engine.propose(self.obs, **CAMERA)
        self.assertEqual([h['frame'] for h in hints], [8, 10, 13])
        for h in hints:
            self.assertFalse(h['observed'] or h['confirmed'] or h['scoreEligible'])
            self.assertTrue(h['predicted'])
            self.assertNotIn('winner', h)
        with_hint = self.obs[1:] + [dict(hints[0], trackId=1, observed=True)]
        self.assertEqual(self.engine.propose(with_hint, **CAMERA), [])

    def test_abstain(self):
        for r in (None, {}, [], self.obs[:-1], [None]*8):
            self.assertEqual(self.engine.propose(r, **CAMERA), [])
        for key, value in [('xy', [0, 1080]), ('xy', [True, 12]), ('xy', ['1',0]),
                           ('xy', [0, float('nan')]), ('frame', 12), ('frame', 4),
                           ('trackId', True), ('trackId', 2), ('observed', 1),
                           ('interpolated', True), ('cut', True), ('ambiguous', True)]:
            with self.subTest(key=key, value=value):
                rows = self.obs.copy()
                rows[3] = {**rows[3], key:value}
                self.assertEqual(self.engine.propose(rows, **CAMERA), [])
        for key in CAMERA:
            self.assertEqual(self.engine.propose(self.obs, **{**CAMERA, key:50}), [])

    def test_no_future(self):
        early = list(replay(self.obs, **CAMERA))
        full = list(replay(self.obs + [dict(sample(8), xy=[1500,120])], **CAMERA))
        self.assertEqual(early, full[:3])
        self.assertTrue(all(h['asOfFrame'] < h['frame'] for h in full))
        self.assertEqual(list(replay(self.obs[:-1]+[sample(9)], **CAMERA)), [])
        self.assertEqual(list(replay(self.obs[:-1]+[dict(sample(7),availableFrame=9)], **CAMERA)), [])
        with self.assertRaises(ValueError):
            list(replay(self.obs + [sample(7)], **CAMERA))

    def test_no_leak_across_split_or_missing_labels(self):
        arr = np.arange(60, dtype=np.float32).reshape(30,2)
        arr[14] = np.nan
        inputs, targets, t = windows(arr, 0, len(arr))
        self.assertEqual(list(t), [7,22,23])
        for x,y,i in zip(inputs,targets,t):
            np.testing.assert_array_equal(x, arr[i-7:i+1])
            np.testing.assert_array_equal(y, arr[i+np.array([1,3,6])])
        self.assertEqual(list(windows(arr,15,30)[2]), [22,23])

    def test_frozen_results(self):
        for name in ['training', 'evaluation', 'audit']:
            self.assertEqual(json.loads((DIR/(name+'.json')).read_text())['weightsSha256'],
                             sha(DIR/'search.json'))
        report = json.loads((DIR/'evaluation.json').read_text())
        self.assertNotEqual(report['test']['game'],report['trainedOn'])
        self.assertFalse(report['scoreEligible'])
        self.assertEqual(report['results']['clean']['all']['learned']['3']['n'],16247)


if __name__ == '__main__':
    unittest.main()
