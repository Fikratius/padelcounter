"""A shorter apparent travel is common at the far service line."""

import unittest

import numpy as np

from .plai_flash_scene import (
    POSE,
    Camera,
    gravity,
    merge,
    project,
    search_short_arcs,
)


class ShortArcTests(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(POSE)
        self.frames = np.arange(18)
        self.t = self.frames / 30
        self.xyz = [5, 11, 1.5] + self.t[:, None] * [0, 4, 3]
        self.xyz[:, 2] -= 4.905 * self.t**2
        self.xy = project(self.cam, self.xyz)

    def arcs(self, frames, xy, fn=search_short_arcs):
        return list(fn(self.cam, frames, frames / 30, xy, self.cam.rays(xy)))

    def test_short_distant_flight_keeps_scale_and_center(self):
        self.assertLess(np.linalg.norm(self.xy[-1] - self.xy[0]), 70)
        self.assertFalse(self.arcs(self.frames, self.xy, gravity))
        recovered = merge(self.t, self.arcs(self.frames, self.xy))
        self.assertEqual(sorted(recovered), list(self.frames))
        np.testing.assert_allclose(list(recovered.values()), self.xyz, atol=1e-4)

    def test_disconnected_segments_and_stationary_spots(self):
        keep = np.abs(self.frames - 9) > 1
        self.assertFalse(self.arcs(self.frames[keep], self.xy[keep]))
        self.assertFalse(self.arcs(self.frames, np.tile(self.xy[0], (18, 1))))

    def test_reject_trajectory_below_floor(self):
        xyz = self.xyz - [0, 0, 2.5]
        self.assertFalse(self.arcs(self.frames, project(self.cam, xyz)))
