"""Projection tests for the optional offline metric turn fit."""

import unittest

import numpy as np

from .plai_flash_scene import POSE, Camera, project
from .plai_ground_arc import floor_anchors, stable_joins


class MetricArcTest(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(POSE)
        self.ids = np.arange(17)
        self.t = (self.ids - 8)[:, None] / 30

    def world(self, y=6.0, z=0.035, leave=(1.7, 5.0, 3.4)):
        return (
            np.array([5, y, z])
            + np.minimum(self.t, 0) * [2, 6, -4.5]
            + np.maximum(self.t, 0) * leave
            - self.t**2 * [0, 0, 4.905]
        )

    def solve(self, xyz, known=None, ids=None):
        xy = project(self.cam, xyz)
        return floor_anchors(
            self.cam,
            self.ids if ids is None else ids,
            xy,
            self.cam.rays(xy),
            known or {},
        )

    def test_both_halves_and_observed_rays(self):
        for depth in [4, 6, 12.5]:
            xyz = self.world(y=depth)
            got = self.solve(xyz)
            self.assertEqual(len(got), len(self.ids))
            np.testing.assert_allclose([got[i] for i in self.ids], xyz, atol=1e-6)

    def test_free_arc_and_elevated_reversal(self):
        flight = self.world(z=2.0, leave=(2, 6, -4.5))
        self.assertFalse(self.solve(flight))
        self.assertFalse(self.solve(self.world(z=1.0, leave=(-2, -5, 3))))

    def test_conflicting_gravity_and_missing_leg(self):
        xyz = self.world()
        self.assertFalse(self.solve(xyz, {8: xyz[8] + [0, 2, 0]}))
        self.assertNotIn(8, self.solve(xyz, {8: xyz[8]}))
        self.assertFalse(self.solve(xyz[:6], ids=self.ids[:6]))
        self.assertFalse(self.solve(xyz, ids=self.ids + np.where(self.ids > 7, 5, 0)))

    def test_upward_tap_at_one_metre_is_not_a_floor_anchor(self):
        ids = np.arange(21)
        t = (ids - 10)[:, None] / 30
        xyz = (
            [5.0, 4.0, 0.035]
            + np.minimum(t, 0) * [1, 7, -5]
            + np.maximum(t, 0) * [0.83, 5.81, 3.5]
            - t**2 * [0, 0, 4.905]
        )
        self.assertEqual(len(self.solve(xyz, ids=ids)), len(ids))
        self.assertFalse(self.solve(xyz + [0, 0, 0.965], ids=ids))

    def test_reject_long_gap_jump_and_net_chord(self):
        known = np.full((12, 3), np.nan)
        known[0] = [4, 9, 0.3]
        ts = np.arange(12) / 30
        for xyz in [[4, 11, 0.3], [4, 16, 2]]:
            self.assertFalse(stable_joins(ts, known, {5: np.array(xyz)}))
        self.assertIn(5, stable_joins(ts, known, {5: np.array([4, 8, 0.4])}))
