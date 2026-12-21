"""Masked synthetic pixel recovery without access to the PARI match."""
import unittest
import numpy as np
from .physics import _advance
from .serve_fit import project
from .recover_serves import recover


class Recovery(unittest.TestCase):
    def make(self, clock=100.):
        # The last part of the track is invisible to the initial colour filter.
        ts = np.arange(25)/30
        uv = project([_advance([4., 2., .68], [4., 18., 2.8], t, .24)[0] for t in ts])
        tr = [[clock+t, *p, 118, 80] for t, p in zip(ts[:10], uv)]
        rows = [[clock+t, [], [], [[*p, 9, 128, 69, 0]]] for t, p in zip(ts, uv)]
        raw = dict(schema='court-pixels-v1', featureWidth=960, mask=[0, 0, .301, .235],
                   rear=[[clock+t, []] for t in ts], rows=rows)
        feet = [[clock+dt, [[3.5, 18.2], [6., 13.], [1., 1.], [7., 2.]]] for dt in (-1, -.6, -.2)]
        scene = dict(start=clock, end=clock+1, positions=[[clock+t, None] for t in ts])
        return scene, raw, feet, [tr]

    def test_follow_desaturated_and_ignore_score_and_clock(self):
        a, raw, feet, tracks = self.make()
        scene, report = recover(a, raw, feet, tracks)
        flight, = report['flights']
        self.assertIsNotNone(flight['crossing_t'])
        self.assertGreater(flight['inliers'], 18)
        self.assertTrue(all(p is None for t, p in a['positions']))
        b, raw, feet, tracks = self.make(48.)
        raw.update(score='2:0', winner='ignored', audio=[[48, 1]])
        other, _ = recover(b, raw, feet, tracks)
        for (_, p), (_, q) in zip(scene['positions'], other['positions']):
            if p is None:
                self.assertIsNone(q)
            else:
                np.testing.assert_allclose(p, q, atol=1e-6)

    def test_missing_formation_and_broken_track(self):
        scene, raw, feet, tr = self.make()
        self.assertEqual(recover(scene, raw, [], tr)[1]['flights'], [])
        for row in raw['rows'][10:15]:
            row[3] = []
        _, report = recover(scene, raw, feet, tr)
        self.assertTrue(all(f['crossing_t'] is None for f in report['flights']))

    def test_requires_mask_and_aligned_samples(self):
        scene, raw, feet, tr = self.make()
        with self.assertRaises(ValueError):
            recover(scene, {**raw, 'mask': []}, feet, tr)
        raw['rear'][0][0] += 1
        with self.assertRaises(ValueError):
            recover(scene, raw, feet, tr)
