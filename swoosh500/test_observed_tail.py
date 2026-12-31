"""Reacquisition on a measured ray needs several visible exposures."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

from .plai_flash_scene import project
from .plai_observed_tail import _edge, _path, _source, refine
from .test_measured_gap import example


class ObservedTailTest(TestCase):
    def test_ray_not_prediction_or_interpolation(self):
        cam, _, scene, spots = example(width=14)
        spots[9] = []
        x, y, c = spots[8][0]
        spots[8] = [(x + 0.6, y, c)]
        before = deepcopy(scene)
        rows = refine(cam, scene, spots)
        self.assertEqual(set(rows), set(range(8, 16)) - {9})
        for i, row in enumerate(scene["positions"]):
            if i in rows:
                self.assertEqual(scene["provenance"][i], "observed_tail_flight")
                np.testing.assert_allclose(
                    project(cam, np.array([row[1]]))[0], spots[i][0][:2], atol=1e-5
                )
            else:
                self.assertEqual(row, before["positions"][i])
                self.assertEqual(scene["provenance"][i], before["provenance"][i])
        self.assertEqual(scene["coverage"]["observedTailRays"], len(rows))
        self.assertEqual(scene["coverage"]["estimatedDepths"], len(rows))
        self.assertEqual(scene["coverage"]["renderedPositions"], 13 + len(rows))
        with self.assertRaises(ValueError):
            refine(cam, scene, spots)

    def test_isolated_ambiguous_or_weak_flashes_are_not_a_track(self):
        for case in ("single", "double", "weak", "stale", "bad_anchor"):
            with self.subTest(case=case):
                cam, _, scene, spots = example(width=14)
                for i in range(8, 22):
                    x, y, c = spots[i][0]
                    if case == "single" and i != 8:
                        spots[i] = []
                    if case == "double":
                        spots[i].append((x + 1, y, c))
                    if case == "weak":
                        spots[i] = [(x, y, 0.13)]
                    if case == "stale":
                        spots[i] = spots[3]
                    if case == "bad_anchor":
                        spots[7] = []
                self.assertFalse(refine(cam, scene, spots))

    def test_mask_and_field_of_view(self):
        cam, p, _, _ = example()
        for u, v in [(30, 12), (720, 65), (965, 200), (-2, 240), (600, 560)]:
            ray = np.r_[cam.rays(np.array([[u, v]]))[0], 1.0] @ cam.rotation
            self.assertIsNone(_source(cam, [(u, v, 0.99)], cam.center + ray * 10, 3))
        self.assertIsNone(_source(cam, [], 2 * cam.center - p[0], 3))

    def test_mesh_corner_height_and_inverse_contact_stop_search(self):
        for x, v, d in [
            ([5, 9.8, 0.4], [0, 12, 0], 1),
            ([9.8, 19.8, 1], [12, 12, 0], 1),
            ([9.8, 7, 1], [12, 0, 0], 1),
            ([4, 19.7, 3.8], [0, 12, 0], 1),
            ([4, 19.7, 1], [0, -12, 0], -1),
        ]:
            self.assertFalse(list(_path(np.array(x), np.array(v), d, 4)))

    def test_simple_rebounds(self):
        for x, v, axis, kind in [
            ([3, 5, 0.2], [3, 4, -6], 2, "floor"),
            ([4, 19.7, 1], [0, 12, 0], 1, "rear"),
            ([9.8, 2, 1], [12, 0, 0], 0, "side"),
        ]:
            path = list(_path(np.array(x), np.array(v), 1, 3))
            self.assertEqual([r[2] for r in path], [kind] * 3)
            self.assertLess((path[-1][1][axis] - path[0][1][axis]) * v[axis], 0)

    def test_one_post_floor_observation_is_insufficient(self):
        cam, _, _, _ = example()
        start = np.array([3.0, 5.0, 0.2])
        v = np.array([3.0, 4.0, -6.0])
        t = np.arange(-7, 1)[:, None] / 30
        anchors = start + v * t - np.array([0, 0, 4.905]) * t * t
        arc = np.vstack([anchors, [r[1] for r in _path(start, v, 1, 6)]])
        spots = [[(x, y, 0.9)] for x, y in project(cam, arc)]
        arc[8:] = np.nan
        rows = _edge(cam, arc, spots, 7, 1, 6)
        self.assertGreaterEqual(len(rows), 2)
        self.assertTrue(all(kind == "floor" for _, kind, _ in rows.values()))
        spots[9:] = [[] for _ in spots[9:]]
        self.assertFalse(_edge(cam, arc, spots, 7, 1, 6))

    def test_reject_inconsistent_offline_inputs(self):
        for case in ("clock", "length", "physicalCapture", "scoreEligible", "tag"):
            cam, _, scene, spots = example()
            if case == "clock":
                scene["positions"][1][0] += 0.001
            elif case == "length":
                spots.pop()
            elif case == "tag":
                scene["provenance"][8] = "bad"
            else:
                scene[case] = True
            with self.assertRaises(ValueError):
                refine(cam, scene, spots)
