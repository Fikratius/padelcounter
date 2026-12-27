"""Tests for the experimental player-reaction model."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import plai_reaction as reaction
else:
    import plai_reaction as reaction


class PlayerReactionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def stream(self, side=-1, start=0., bins=80, break_clock=False, leak=False):
        path = self.root / 'optical.jsonl'
        with path.open('w') as f:
            print(json.dumps(dict(schema='swoosh-rays-v1', clockId='twin-pixels',
                                  fps=50, start=start, matchId='test')), file=f)
            for i in range(10 * bins):
                t = start + i/50
                frame = dict(t=t, readyAt=t+.2, candidates=[])
                if i % 10 == 0:
                    player = dict(side=side, observed=True, xy=[2, 10+side*(4+i/1000)])
                    frame['players'] = dict(t=t, readyAt=t+.2, players=[player])
                if break_clock and i == 35:
                    continue
                if leak:
                    frame['winner'] = 'near'
                print(json.dumps(frame), file=f)
        return path

    def test_mirror_without_ball(self):
        a, b = (reaction.features(self.stream(side=s)) for s in (-1, 1))
        np.testing.assert_allclose(a[2], b[2], atol=1e-6)
        self.assertGreater(np.max(abs(a[3])), .01)
        np.testing.assert_allclose(a[3], -b[3], atol=1e-6)

    def test_clock_and_source_independence(self):
        short = reaction.features(self.stream())
        long = reaction.features(self.stream(start=570., bins=100))
        for i in [2, 3]:
            np.testing.assert_array_equal(short[i], long[i][:len(short[0])])
        np.testing.assert_allclose(short[1] - short[0], 2.78)
        np.testing.assert_allclose(long[0][:len(short[0])]-short[0], 570.)

    def test_reject_extra_fields_gaps_and_wrong_training_source(self):
        with self.assertRaises(ValueError):
            reaction.features(self.stream(leak=True))
        with self.assertRaises(ValueError):
            reaction.features(self.stream(break_clock=True))
        with self.assertRaises(ValueError):
            reaction.features(self.stream(), train_id='plai-152-330')

    def test_only_release_observed_peaks_with_no_point_award(self):
        t = np.arange(140)/5
        strength = np.zeros_like(t)
        strength[[20, 45, 90, 139]] = .8
        near = np.full_like(t, .7)
        near[90:95] = .5
        events = list(reaction.peaks((t, t+2.78, strength, near)))
        self.assertEqual([e['t'] for e in events], [4.4, 18.4])
        self.assertEqual([e['side'] for e in events], ['near', None])
        for event in events:
            self.assertFalse(event['scoreEligible'])
            self.assertAlmostEqual(event['availableAt'] - event['t'], 4.38)

    def test_motion_rejects_teleporting_players(self):
        self.assertEqual(len(reaction.motion(np.array([[9., 3.]]), np.array([[1., 3.]]))), 0)


if __name__ == '__main__':
    unittest.main()
