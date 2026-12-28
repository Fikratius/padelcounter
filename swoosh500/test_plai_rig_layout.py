from dataclasses import replace
import unittest

import numpy as np

from .plai_rig_layout import (LAYOUTS, REPLAY, SIGMA_PX, camera_rig, compare, coverage,
                              crossings, depth_sigma, diameter, handoff, rays, source)


class LayoutTest(unittest.TestCase):
    def test_single_housing_both_orientations(self):
        for direction in (-1, 1):
            for changes in LAYOUTS.values():
                rig = camera_rig(REPLAY, mount=direction, **changes)
                channels = rig.channels()
                self.assertEqual([c.mesh for c in channels], [True, True, False, False])
                self.assertTrue(all((c.o[1]-10)*direction > 0 for c in channels))
                for a,b in [channels[:2], channels[2:]]:
                    self.assertAlmostEqual(b.o[0]-a.o[0], rig.baseline)
                    self.assertEqual(a.side, b.side)

    def test_mesh_at_wire_and_hole(self):
        rig = camera_rig(3)
        # Place pupils 3 pitches apart. Their centre rays point through
        # the middle of a cell except when placed on a horizontal strand.
        cell = replace(rig, baseline=3*rig.pitch, yaw=0., phase_x=0., phase_z=rig.pitch/2)
        wire = replace(cell, phase_z=0.)
        xyz = np.array([[5., 2., rig.z],[5., 18., rig.z]])
        for i, (a,b) in enumerate(zip(cell.channels(), wire.channels())):
            fov, one, _ = rays(a, xyz)
            np.testing.assert_array_equal(fov, [i < 2, i >= 2])
            np.testing.assert_array_equal(one, fov)
            _, blocked, _ = rays(b, xyz)
            np.testing.assert_array_equal(blocked, [False, i >= 2])

    def test_resolution_and_baseline(self):
        rig = replace(camera_rig(REPLAY), yaw=0.)
        xyz = np.array([[5., 18., rig.z]])
        sigma = depth_sigma(rig.channels()[2:], xyz)[0]
        expected = np.sqrt(2)*SIGMA_PX*(8-rig.depth-rig.gap)**2/(rig.channels()[2].fx*rig.baseline)
        self.assertAlmostEqual(sigma, expected, places=4)
        for variant in (replace(rig, width=1280, height=800), replace(rig, baseline=2*rig.baseline)):
            self.assertAlmostEqual(depth_sigma(variant.channels()[2:], xyz)[0], sigma/2)
        self.assertTrue(np.isinf(depth_sigma(replace(rig, baseline=0.).channels()[2:], xyz)[0]))

    def test_ball_diameter_on_axis(self):
        camera = camera_rig(REPLAY).channels()[2]
        depths = np.array([1., 4., 10.])
        xyz = camera.o+depths[:,None]*camera.f
        np.testing.assert_allclose(diameter(camera, xyz, depths),
                                   .065*np.sqrt(camera.fx*camera.fy)/depths)

    def test_missing_frames_and_wrong_data(self):
        data = dict(source='PLAI', offline=True, physicalCapture=False, synthetic=True,
                    scoreEligible=False, positions=[[0.,None],[.1,[5.,7.,1.]],[.2,[5.,12.,1.]]],
                    provenance=[None,'original','range_prior'])
        report = compare(data, [REPLAY])
        self.assertEqual(report['sourceFrames'], 3)
        self.assertEqual(report['denominators']['all'], 2)
        self.assertEqual(report['denominators']['original'], 1)
        for override in (dict(scoreEligible=True), dict(physicalCapture=True), dict(provenance=[]),
                         dict(positions=[[0., None],[2.,[2.,3.,4.]],[1., None]])):
            with self.assertRaises(ValueError):
                source(dict(data, **override))

    def test_stereo_requires_two_clear_views(self):
        xyz = np.random.default_rng(21).uniform([0,0,.033],[10,20,4],(100,3))
        for params in LAYOUTS.values():
            fov, one, two, precision, large = coverage(camera_rig(9, **params), 9, xyz)
            self.assertTrue(np.all((precision <= two) & (two <= one) & (one <= fov) & (large <= one)))

    def test_handoff_uses_complete_crossings_only(self):
        frames = [[i/30, [5., 10.+(i-6.5)*.5, 1.]] for i in range(14)]
        frames[0][1] = None
        spans = crossings(frames)
        self.assertEqual(spans.tolist(), [list(range(12))])
        trials = np.zeros((1, 5, 13), dtype=bool)
        trials[0, 1, [3,7]] = True
        self.assertEqual(handoff(trials, spans, 1), 0)
        self.assertEqual(handoff(trials, spans, 3), 100)
        for invalid in (None, [5., 2., 1.], [5., 10.1, 1.]):
            frames[5][1] = invalid
            self.assertEqual(len(crossings(frames)), 0)
