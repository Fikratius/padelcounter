"""Local, label-free checks of blue-court optics and range transfer."""

import importlib.util
import unittest

import numpy as np

from . import plai_deep_court as deep


class DeepCourtTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV required')
    def test_motion_requires_both_neighbors_and_visible_pixel(self):
        background = np.zeros((315, 470, 3), np.uint8)
        image = background.copy()
        image[197:200, 240:243, 1] = 210
        image[126, 71, 1] = 240
        image[71, 401, 1] = 245
        self.assertFalse(deep.dots(background, image, image))
        self.assertFalse(deep.dots(image, image, background))
        spots = deep.dots(background, image, background)
        self.assertGreater(len(spots), 0)
        for spot in spots:
            self.assertAlmostEqual(spot[0], 486)
            self.assertAlmostEqual(spot[1], 198)

    def test_short_or_static_or_clutter(self):
        def chain(speed, clutter=0):
            return [[(420 + i * speed, 200, 131, clutter, 4, 2)] for i in range(9)]

        def run(rows):
            return deep.validate(deep.motion_links(rows))

        self.assertEqual(len(run(chain(3))), 9)
        self.assertFalse(run(chain(3)[:4]))
        self.assertFalse(run(chain(0)))
        self.assertFalse(run(chain(4, 15)))
        self.assertFalse(run(chain(42)))

    def test_strict_filter_rejects_shoes_and_keeps_compact_flight(self):
        pixels = np.c_[400 + 3 * np.arange(12), np.full(12, 210.0)]
        support = {i: (x, y, 140.0, 0.0, 4.0, 0.0) for i, (x, y) in enumerate(pixels)}
        shoes = {i: (x, y, 140.0, 3.0, 5.0, 0.0) for i, (x, y) in enumerate(pixels)}
        self.assertTrue(deep.uncluttered(pixels, support).all())
        self.assertFalse(deep.uncluttered(pixels, shoes).any())
        self.assertFalse(deep.uncluttered(pixels, {}).any())
        self.assertFalse(deep.uncluttered(pixels[:5], support).any())

    def test_no_bridging_long_dropouts(self):
        rows = [[(480 + i * 4, 196, 160, 0, 4, 2)] for i in range(14)]
        rows[5:9] = [[], [], [], []]
        track = deep.validate(deep.motion_links(rows))
        self.assertEqual(set(track), set(range(14)) - set(range(5, 9)))

    def test_reject_unmasked_or_incompatible(self):
        for k, v in (('scoreEligible', True), ('physicalCapture', True), ('audioUsed', True)):
            scene = dict(
                synthetic=True,
                offline=True,
                scoreEligible=False,
                audioUsed=False,
                physicalCapture=False,
                calibrationCertified=False,
                source='PLAI',
            )
            scene[k] = v
            with self.assertRaises(ValueError):
                deep.reconstruct(scene, [], {}, [])

    @unittest.skipUnless(importlib.util.find_spec('sklearn'), 'scikit-learn required')
    def test_range_supervision_from_offline_contiguous_tracks(self):
        scene = dict(
            synthetic=True,
            offline=True,
            scoreEligible=False,
            physicalCapture=False,
            positions=[[i / 8, None] for i in range(900)],
            source='PLAI',
        )
        with self.assertRaisesRegex(ValueError, 'clock'):
            deep.prior(None, scene)
        scene['scoreEligible'] = True
        with self.assertRaisesRegex(ValueError, 'Offline'):
            deep.prior(None, scene)

    @unittest.skipUnless(
        importlib.util.find_spec('cv2') and importlib.util.find_spec('scipy'),
        'OpenCV and SciPy required',
    )
    def test_preserve_anchors_and_reproject_without_gap_invention(self):
        camera, _ = deep.geometry()
        dt = np.arange(26) / 30
        path = np.stack((4 + 2 * dt, 9 + 8 * dt, 1 + 4.4 * dt - 4.905 * dt**2), axis=1)
        pixels = deep.project(camera, path)
        pixels[12:14] = np.nan
        original = np.full_like(path, np.nan)
        original[10] = path[10]

        class Ideal:
            def predict(self, features):
                return np.linalg.norm(camera.center - path, axis=1)

        contrary = {10: (350.0, 260.0, 130.0, 0.0, 2.0, 0.0)}
        observed, world = deep.combine(
            camera, pixels, np.ones(len(path)), original, contrary, Ideal()
        )
        np.testing.assert_array_equal(world[10], path[10])
        self.assertTrue(np.isnan(world[12:14]).all())
        self.assertGreater(np.isfinite(world[:, 0]).sum(), 16)
        self.assertLess(deep.check_rays(camera, world, observed), 0.01)
