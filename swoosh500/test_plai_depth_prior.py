import unittest
import numpy as np
from .plai_depth_prior import load, motion, smooth
from .plai_flash_scene import Camera, POSE, project


class Prior(unittest.TestCase):
    def test_smooth(self):
        t = np.arange(24)/30
        c = np.array([5., -2., 5.])
        xyz = np.array([2., 8., 1.4])+t[:, None]*[2., 4., 3.]
        xyz[:, 2] -= 4.905*t*t
        depth = np.linalg.norm(xyz-c, axis=1)
        rays = (xyz-c)/depth[:, None]
        anchors = xyz.copy()
        anchors[6:14] = np.nan
        q = smooth(t, c, rays, anchors, depth+.6, np.ones(23, bool), np.zeros(22, bool))
        self.assertLess(np.max(np.abs(xyz-q)), .03)
        self.assertLess(np.max(np.abs(np.cross(q-c, rays))), 1.e-8)

    def test_break_and_stationary(self):
        xy = np.array([[200+i*6., 200.] for i in range(12)])
        xy[-4:] = xy[-4]
        features, linked, broken, moving = motion(np.r_[0:4, 20:28], xy)
        self.assertEqual(features.shape, (12, 20))
        self.assertFalse(linked[3])
        self.assertFalse(moving[3:5].any())
        self.assertFalse(moving[-4:].any())
        self.assertTrue(moving[1])

    def test_mask_and_reprocessing(self):
        path = [[5., float(i+4), 1.] for i in range(7)]
        scene = dict(source='PLAI', offline=True, synthetic=True, physicalCapture=False,
                     positions=[[i/30, p] for i,p in enumerate(path)], scoreEligible=False,
                     provenance=['initial']*len(path))
        uv = project(Camera(POSE), np.asarray(path))
        tracks = [dict(frame=i, readyFrame=i+12, x=x, y=y, scoreEligible=False,
                       provenance='source_candidate') for i,(x,y) in enumerate(uv)]
        np.testing.assert_array_equal(load(scene, tracks)[1], np.arange(7))
        for bad in [dict(scene, rangePrior={}), dict(scene, physicalCapture=True),
                    dict(scene, scoreEligible=True)]:
            with self.assertRaises(ValueError):
                load(bad, tracks)
        for x,y in [(80, 85), (824, 42), (530, 260)]:
            with self.assertRaises(ValueError):
                load(scene, [dict(tracks[0], x=x, y=y)]+tracks[1:])
