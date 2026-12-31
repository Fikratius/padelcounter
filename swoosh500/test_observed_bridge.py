"""Small, generated flights for offline measured bridge tests."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

from .plai_flash_scene import project
from .plai_observed_bridge import refine
from .test_measured_gap import example


class ObservedBridgeTest(TestCase):
    def test_sparse_support_and_actual_ray_not_fitted_centre(self):
        cam, p, scene, spots = example()
        for i in [6, 12]:
            scene["provenance"][i] = scene["positions"][i][1] = None
            spots[i] = []
        spots[9] = []
        x, y, c = spots[8][0]
        spots[8] = [(x + 0.6, y, c)]
        before = deepcopy(scene)
        rows = refine(cam, scene, spots)
        self.assertEqual(set(rows), {8, 10})
        for i, (q, mode, evidence) in rows.items():
            self.assertEqual(mode, "bridge")
            self.assertEqual(evidence[:3], spots[i][0])
            self.assertEqual(scene["provenance"][i], "observed_bridge")
            np.testing.assert_allclose(
                project(cam, q[None])[0], spots[i][0][:2], atol=1e-5
            )
        self.assertGreater(np.linalg.norm(p[8] - rows[8][0]), 1e-4)
        for i in set(range(27)) - rows.keys():
            self.assertEqual(before["positions"][i], scene["positions"][i])
            self.assertEqual(before["provenance"][i], scene["provenance"][i])
        self.assertFalse(scene["scoreEligible"])
        self.assertEqual(scene["coverage"]["observedBridgeRays"], 2)
        self.assertEqual(scene["coverage"]["estimatedDepths"], 2)
        with self.assertRaises(ValueError):
            refine(cam, scene, spots)

    def test_no_single_flank_and_no_off_clock_or_synthetic_support(self):
        for i in (6, 7, 11, 12):
            cam, _, scene, spots = example()
            spots[i] = []
            self.assertFalse(refine(cam, scene, spots))
        for key in ("offline", "synthetic", "physicalCapture", "scoreEligible"):
            cam, _, scene, spots = example()
            scene[key] = not scene[key]
            with self.assertRaises(ValueError):
                refine(cam, scene, spots)
        cam, _, scene, spots = example()
        with self.assertRaises(ValueError):
            refine(cam, scene, spots[:-1])
        scene["positions"][0][0] = 0.1
        with self.assertRaises(ValueError):
            refine(cam, scene, spots)

    def test_no_weak_tied_masked_or_unobserved_centre(self):
        cam, _, scene, spots = example()
        spots[8] *= 2
        spots[9] = [(*spots[9][0][:2], 0.19)]
        spots[10] = [(1, 1, 1)]
        self.assertFalse(refine(cam, scene, spots))
        cam, _, scene, spots = example(width=7)
        for i in range(9, 14):
            spots[i] = []
        self.assertFalse(refine(cam, scene, spots))
        cam, _, scene, spots = example(width=9)
        self.assertFalse(refine(cam, scene, spots))

    def test_isolated_match_does_not_confirm_a_bridge(self):
        cam, _, scene, spots = example()
        spots[8] = spots[10] = []
        self.assertFalse(refine(cam, scene, spots))

    def test_depth_jump_or_reversal(self):
        for shift in ([1, 0, 0], [0, -1.5, 0]):
            cam, p, scene, spots = example()
            for i in (11, 12):
                q = p[i] + shift
                scene["positions"][i][1] = q.tolist()
                spots[i] = [(*project(cam, q[None])[0], 0.95)]
            self.assertFalse(refine(cam, scene, spots))

    def test_not_through_net_and_no_reversal(self):
        for reverse in [True, False]:
            cam, p, scene, spots = example()
            if reverse:
                p[12] = p[10]
            else:
                p[:, 1] += 10 - p[9, 1]
                p[:, 2] -= p[9, 2] - 0.6
            for i, (x, y) in enumerate(project(cam, p)):
                spots[i] = [(x, y, 0.9)]
                if scene["positions"][i][1] is not None:
                    scene["positions"][i][1] = p[i].tolist()
            self.assertFalse(refine(cam, scene, spots))
