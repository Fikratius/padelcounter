"""Geometry and provenance controls. No outcome labels or private video."""
import importlib.util
import unittest

import numpy as np

from . import plai_sparse_scene as scene


class SparseSceneTests(unittest.TestCase):
    def test_no_estimates_across_gaps_or_distinct_flights(self):
        ts = np.array([0., .133, .266, .366, .500])
        keep = {0:[5., 3., 1.], 1:[5., 4., 1.], 3:[5., 5., 1.], 4:[5., 6., 1.]}
        arc = (0, 1, np.array([keep[0], keep[1]]), .1)
        grid, provenance = scene._grid(ts, keep, [arc])
        self.assertEqual(len(grid), 1800)
        self.assertEqual(provenance.count('measured_ray'), 4)
        self.assertEqual(provenance.count('gravity_between_adjacent_rays'), 3)
        self.assertGreater(grid[2][1][2], 1.)
        self.assertIsNone(grid[6][1])
        self.assertIsNone(grid[13][1])
        self.assertIsNone(grid[16][1])

    def test_zero_motion_means_no_ball(self):
        stamps = (594032+np.rint(np.arange(480)*30/8).astype(int)*1000//30).tolist()
        sparse, dense = scene.scenes(None, 2., dict(ptsMs=stamps), [[]]*480, [[]]*480)
        self.assertEqual(sparse['offset'], 594.032)
        self.assertEqual(sparse['positions'][1], [.133, None])
        self.assertEqual(len(sparse['positions']), 480)
        for doc in (sparse, dense):
            self.assertFalse(doc['scoreEligible'])
            self.assertFalse(doc['physicalCapture'])
            self.assertTrue(all(xyz is None for _, xyz in doc['positions']))

    def test_bad_clock_rejected(self):
        with self.assertRaises(ValueError):
            scene.scenes(None, 0., dict(ptsMs=[100]*480), [[]]*480, [[]]*480)
        with self.assertRaises(ValueError):
            scene._grid(np.array([0., .125]), {}, [])

    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV required for pose')
    def test_gravity_fits_only_measured_rays(self):
        camera, rms = scene.geometry()
        self.assertLess(rms, 5.)
        t = np.rint(np.arange(7)*30/8)/30
        xyz = np.c_[4+t, 12*t+3, 1+4*t-4.905*t*t]
        pixels = scene.project(camera, xyz)
        dots = [[(100., *p)] for p in pixels]
        recovered, _ = scene.recover(camera, t, dots)
        self.assertEqual(len(recovered), len(t))
        np.testing.assert_allclose([recovered[i] for i in range(len(t))], xyz, atol=.01)
        dots[3] = []
        self.assertFalse(scene.recover(camera, t, dots)[0])
        self.assertFalse(scene.recover(camera, t, [[(100., 400., 100.)]]*len(t))[0])


if __name__ == '__main__':
    unittest.main()
