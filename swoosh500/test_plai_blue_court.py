import importlib.util
import unittest

import numpy as np

from . import plai_blue_court as blue


@unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('scipy'),
                     'OpenCV and SciPy required for calibration')
class BlueCourtTests(unittest.TestCase):
    def test_geometry_and_lens(self):
        camera, rms = blue.geometry()
        self.assertLess(rms, 6.)
        self.assertTrue(2 < camera.center[2] < 6)
        xy = np.array([[480,270], [375,210], [115,465], [850,460], [480,130]], float)
        rays = np.c_[camera.rays(xy), np.ones(len(xy))] @ camera.rotation
        projected = blue.project(camera, camera.center+6*rays)
        np.testing.assert_allclose(projected, xy, atol=1e-5)

    @unittest.skipUnless(importlib.util.find_spec('sklearn'), 'scikit-learn required')
    def test_invalid_observations(self):
        cam, _ = blue.geometry()
        obs = dict(t=0., frame=0, x=470, y=300, provenance='source_candidate', scoreEligible=False)
        for track, reason in (([], 'Too few'), ([obs, obs], 'masked'),
                              ([dict(obs, x=40, y=30)], 'masked'),
                              ([dict(obs, scoreEligible=True)], 'masked')):
            with self.assertRaisesRegex(ValueError, reason):
                blue.positions(cam, track, 9000)
