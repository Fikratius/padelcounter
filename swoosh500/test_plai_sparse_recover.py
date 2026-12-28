"""Sparse recovery geometry. These tests use no match labels or recordings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import unittest

import numpy as np

from . import plai_sparse_recover as recovery


class Certain:
    def predict_proba(self, inputs):
        return np.tile([0., 1.], (len(inputs), 1))


class SparseRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.ts = np.rint(np.arange(480)*30/8)/30

    def test_requires_motion_and_temporal_support(self):
        times = self.ts[:6]
        dots = [[(90., 370.+72*t, 100.+400*t)] for t in times]
        blank = [[] for _ in times]
        static = [dots[0]]*len(times)
        self.assertFalse(recovery.trajectories(times, static, static, Certain()))
        self.assertFalse(recovery.trajectories(times, blank, blank, Certain()))
        self.assertEqual(len(recovery.trajectories(times, dots, dots, Certain())), len(times))
        lone = [dots[0], dots[1]] + blank[2:]
        self.assertFalse(recovery.trajectories(times, lone, lone, Certain()))

    def test_only_interpolate_one_bracketed_missing_exposure(self):
        keep = {i:[5., 3.+5*t, 1.2] for i,t in enumerate(self.ts[:11])
                if i not in (2, 6, 7, 9)}
        grid, origin = recovery.expand(self.ts, keep)
        self.assertEqual(len(grid), 1800)
        self.assertEqual(origin[8], 'one_missed_exposure')
        self.assertEqual(origin[0], 'observed_ray')
        self.assertIsNone(origin[22])
        self.assertIsNone(origin[34])
        self.assertIsNone(grid[-1][1])
        keep[3][1] += 2.
        self.assertIsNone(recovery.expand(self.ts, keep)[1][8])

    def test_cannot_fly_through_net_or_bridge_impossible_jump(self):
        pts = {0:[5., 9., .4], 1:[5., 11., .5], 2:[5., 2., .5]}
        grid, _ = recovery.expand(self.ts, pts)
        for j in [1,2,3,5,6,7]:
            self.assertIsNone(grid[j][1])

    def test_unmasked_or_unknown_video_rejected_before_decode(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'unrecognised.mp4'
            p.write_bytes(b'test')
            with self.assertRaises(ValueError):
                recovery.run(p, p, p, Path(d)/'result')

    def test_reject_nonphysical_clock(self):
        with self.assertRaises(ValueError):
            recovery.expand(self.ts+.025, {})
        with self.assertRaises(ValueError):
            list(recovery.recover([], [], {}))

    @unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('scipy'),
                         'OpenCV and SciPy required')
    def test_prior_depth_preserves_rays_and_fixed_anchors(self):
        cam, _ = recovery.sparse.geometry()
        t = self.ts[:7]
        xyz = np.c_[4+t, 12*t+2, 1+4*t-4.905*t*t]
        pixels = recovery.project(cam, xyz)

        class Approximate:
            def predict(self, inputs):
                return np.linalg.norm(xyz-cam.center, axis=1)+.25

        fitted = recovery.distances(cam, t, dict(enumerate(pixels)),
                                    {0:xyz[0].tolist()}, Approximate())
        self.assertEqual(len(fitted), len(t))
        self.assertEqual(fitted[0], xyz[0].tolist())
        output = np.array([fitted[i] for i in range(len(t))])
        self.assertTrue(recovery.physical(output))
        np.testing.assert_allclose(recovery.project(cam, output), pixels, atol=.01)
        self.assertFalse(recovery.distances(cam, t, {}, {}, Approximate()))

    def test_silhouettes_do_not_cross_halves(self):
        rows = [[[2., 3.+t], [7., 17.-t]] for t in self.ts[:12]]
        rows[5] = []
        result = recovery.stabilize(self.ts[:12], rows)
        for row in result:
            self.assertEqual(len(row), 2)
            self.assertLess(row[0][1], 10)
            self.assertGreater(row[1][1], 10)
        self.assertFalse(any(recovery.stabilize(self.ts[:5], [[]]*5)))

    def test_non_monotone_or_missing_time_rejected(self):
        for bad in (np.nan, self.ts[1], self.ts[0]):
            t = self.ts.copy()
            t[2] = bad
            with self.assertRaises(ValueError):
                recovery.expand(t, {})

    @unittest.skipUnless(importlib.util.find_spec('sklearn'), 'scikit-learn required')
    def test_reject_certified_or_unrelated_data(self):
        with self.assertRaises(ValueError):
            recovery.depth_model(None, dict(source='PLAI', physicalCapture=False,
                                            synthetic=True, offline=True, scoreEligible=True))
        with self.assertRaises(ValueError):
            recovery.learn_appearance([])
