"""Synthetic checks for point proposals, clock alignment and model separation."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import plai_twin_events as events
from . import plai_twin_outcome as outcome


def model():
    return dict(schema=events.MODEL, gate=.5, sideMargin=events.SIDE_MARGIN,
                timing=[1.] + [0.]*events.FEATURES, scoreEligible=False,
                outcome=dict(schema=outcome.MODEL, coefficients=[1.]*21, scoreEligible=False))


class Trial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def stream(self, code='test', start=0, side=-1, count=271, ends=(150,), static=False):
        path = self.root/f'rig-{code}-{start}'/'optical.jsonl'
        path.parent.mkdir(exist_ok=True)
        with path.open('w') as f:
            print(json.dumps(dict(schema='swoosh-rays-v1', clockId='twin-pixels',
                                  fps=50, start=start, matchId=f'plai-{code}-{start}')), file=f)
            for i in range(count):
                t = start + i/50
                candidates = []
                if any(end-50 < i <= end for end in ends):
                    angle = 0 if static else i*.01
                    candidates.append(dict(side=side, camera=f'{side}:0', readyAt=t+.2,
                                           provenance='input_ray',
                                           direction=[side*math.cos(angle), math.sin(angle), 0.]))
                print(json.dumps(dict(t=t, readyAt=t+.2, candidates=candidates)), file=f)
        return path

    def test_clock_alignment_causal_and_no_end_of_input_trigger(self):
        self.assertEqual(list(events.predict(model(), self.stream(count=270))), [])
        stream = self.stream()
        first = list(events.predict(model(), stream))
        self.assertEqual(len(first), 1)
        self.assertAlmostEqual(first[0]['t'], 3-outcome.ORIGIN)
        self.assertAlmostEqual(first[0]['availableAt'], 5.6-outcome.ORIGIN)
        self.assertIs(first[0]['scoreEligible'], False)
        more = self.stream(count=800, ends=(150, 390, 650))
        extended = list(events.predict(model(), more))
        self.assertEqual(extended[:1], first)
        self.assertEqual(len(extended), 2)
        self.assertGreaterEqual(extended[1]['t']-extended[0]['t'], 8)
        expected = {row['estimateAt']:row for row in outcome.predict(model()['outcome'], more)}
        for row in extended:
            near = expected[row['t']]['nearProbability']
            self.assertEqual(row['nearProbability'], near)

    def test_mirror_invariant_timing_and_reversed_winner(self):
        a, = events.predict(model(), self.stream(side=-1))
        b, = events.predict(model(), self.stream(side=1))
        self.assertEqual([a['side'], b['side']], ['near','far'])
        self.assertEqual((a['t'], a['p']), (b['t'], b['p']))
        self.assertAlmostEqual(a['nearProbability'] + b['nearProbability'], 1)
        neutral = model()
        neutral['outcome']['coefficients'] = [0.]*21
        row, = events.predict(neutral, self.stream())
        self.assertIsNone(row['side'])

    def test_empty_static_and_continuing_observations(self):
        for kwargs in (dict(ends=()), dict(static=True), dict(ends=(150, 200, 250))):
            self.assertEqual(list(events.predict(model(), self.stream(**kwargs))), [])

    def test_rejects_labels_late_samples_bad_clock_and_unsafe_model(self):
        path = self.stream()
        lines = path.read_text().splitlines()
        for patch in (dict(t=1), dict(readyAt=8), dict(winner='near'),
                      dict(players=dict(t=0, readyAt=1, players=[]))):
            path.write_text('\n'.join([lines[0], json.dumps({**json.loads(lines[1]), **patch}),
                                        *lines[2:]]))
            with self.assertRaises(ValueError):
                list(events.predict(model(), path))
        for patch in (dict(timing=[0.]), dict(gate=np.nan), dict(scoreEligible=True)):
            with self.assertRaisesRegex(ValueError, 'model|parameters'):
                list(events.predict({**model(), **patch}, self.stream()))

    def test_training_uses_fixed_clips_only(self):
        for code, start in outcome.TRAIN:
            self.stream(code, start, count=1300, ends=(150, 410, 1150))
            (self.root/f'456242{code}.json').write_text(json.dumps([
                dict(t=start+3, side='near', confidence='high'),
                dict(t=start+23, side='far', confidence='medium')]))
        (self.root/'456242999.json').write_text('unreadable')
        frozen = events.fit(self.root, self.root)
        self.assertEqual(set(frozen['localHitExtraMiss']), {k for k, _ in outcome.TRAIN})
        self.assertEqual(frozen['outcome']['trainingPoints'], 6)
        self.assertIs(frozen['scoreEligible'], False)
        json.dumps(frozen, allow_nan=False)
        with self.assertRaises(ValueError):
            events.training(self.root, self.root, '999', 0)


class ExtendedClips(unittest.TestCase):
    def test_disjoint_videos_in_calibration(self):
        from unittest.mock import patch
        groups_seen = []
        root,more = Path('original'),Path('added')

        def data(folder, labels, clip, start):
            self.assertEqual(folder,root if (clip,start) in outcome.TRAIN else more)
            return dict(group=clip,x=np.zeros((4,16)))

        def fitted(parts):
            groups_seen.append(sorted(row['group'] for row in parts))
            return np.zeros(17)

        with patch.object(events,'training',side_effect=data), \
             patch.object(events,'linear',side_effect=fitted), \
             patch.object(events,'counts',return_value=np.array([1,1,1])), \
             patch.object(outcome,'fit',return_value={}):
            fit = events.fit(root,root,extra=more)
        self.assertEqual(len(fit['localHitExtraMiss']),6)
        for (key,clip,*_),used in zip(outcome.sources(root,more),groups_seen):
            self.assertNotIn(clip,used)
            self.assertNotIn('219',used)
            self.assertEqual(len(used),4)
        self.assertEqual(groups_seen[-1],['152','152','154','154','232','232'])

    def test_extended_side_model_rejects_wrong_videos(self):
        import tempfile
        from unittest.mock import patch
        from .plai_twin_more import extra
        with tempfile.TemporaryDirectory() as tmp, patch('swoosh500.plai_twin_more.archived',
                                                         return_value=Path(__file__)):
            with self.assertRaisesRegex(ValueError,'unexpected training source'):
                extra(Path(tmp),Path(tmp)/'unused',Path(tmp)/'new')


if __name__ == '__main__':
    unittest.main()
