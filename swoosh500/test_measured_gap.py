"""Source-pixel safeguards. No exposure can be invented or overwritten."""

import unittest

import numpy as np

from .plai_flash_scene import POSE, Camera, project
from .plai_measured_gap import refine


def example(start=8, width=3):
    cam = Camera(POSE)
    t = np.arange(27)[:, None] / 30
    p = (
        np.array([5.0, 5.0, 1.5])
        + t * np.array([1.0, 7.0, 3.0])
        - t * t * np.array([0.0, 0.0, 4.905])
    )
    uv = project(cam, p)
    spots = [[(float(x), float(y), 0.88)] for x, y in uv]
    hidden = range(start, start + width)
    scene = {
        "offline": True,
        "scoreEligible": False,
        "synthetic": True,
        "physicalCapture": False,
        "positions": [
            [i / 30, None if i in hidden else q.tolist()] for i, q in enumerate(p)
        ],
        "provenance": [
            None if i in hidden else "gravity_anchor" for i in range(len(p))
        ],
        "coverage": {"estimatedDepths": 0, "renderedPositions": len(p) - width},
    }
    return cam, p, scene, spots


class MeasuredGapTest(unittest.TestCase):
    def test_actual_bearings_only(self):
        cam, p, scene, spots = example()
        spots[9] = []
        rows = refine(cam, scene, spots)
        self.assertEqual(set(rows), {8, 10})
        self.assertIsNone(scene["positions"][9][1])
        self.assertEqual(scene["coverage"]["renderedPositions"], 26)
        self.assertFalse(scene["scoreEligible"])
        for i in rows:
            self.assertEqual(rows[i][1], "paired")
            np.testing.assert_allclose(rows[i][0], p[i], atol=1e-6)
        for i in set(range(27)) - {8, 9, 10}:
            self.assertEqual(scene["positions"][i][1], p[i].tolist())
        with self.assertRaises(ValueError):
            refine(cam, scene, spots)

    def test_two_candidates_or_weak(self):
        cam, _p, scene, spots = example()
        spots[8] += spots[8]
        spots[9] = [(0.0, 0.0, 0.95)]
        spots[10] = [(*spots[10][0][:2], 0.14)]
        self.assertEqual(refine(cam, scene, spots), {})

    def test_depth_switch(self):
        cam, _p, scene, spots = example()
        for i in range(11, 18):
            scene["positions"][i][1][1] += 1
        self.assertEqual(refine(cam, scene, spots), {})

    def test_reversal(self):
        cam, p, scene, spots = example()
        for i in range(11, 18):
            scene["positions"][i][1] = p[22 - i].tolist()
        self.assertEqual(refine(cam, scene, spots), {})

    def test_edges_stop_at_three(self):
        cam, _p, scene, spots = example(8, 10)
        rows = refine(cam, scene, spots)
        self.assertEqual(set(rows), {8, 9, 10, 15, 16, 17})
        self.assertTrue(all(mode == "edge" for q, mode, spot in rows.values()))
        for i in range(11, 15):
            self.assertIsNone(scene["positions"][i][1])

    def test_no_motion_evidence(self):
        cam, _p, scene, spots = example(8, 10)
        spots[8] = spots[9] = spots[16] = spots[17] = []
        self.assertFalse(refine(cam, scene, spots))

    def test_source_ray_is_preserved(self):
        cam, p, scene, spots = example()
        x, y, c = spots[8][0]
        spots[8] = [(x + 0.5, y, c)]
        rows = refine(cam, scene, spots)
        q = rows[8][0]
        self.assertGreater(np.linalg.norm(q - p[8]), 1e-4)
        np.testing.assert_allclose(project(cam, q[None, :])[0], [x + 0.5, y], atol=1e-5)

    def test_provenance_clock_and_scope(self):
        for mutate in [
            lambda s: s.update(offline=False),
            lambda s: s.update(scoreEligible=True),
            lambda s: s.update(physicalCapture=True),
            lambda s: s["positions"][0].__setitem__(0, 0.2),
            lambda s: s["provenance"].__setitem__(2, None),
        ]:
            cam, _p, scene, spots = example()
            mutate(scene)
            with self.assertRaises(ValueError):
                refine(cam, scene, spots)
        cam, _p, scene, spots = example()
        with self.assertRaises(ValueError):
            refine(cam, scene, spots[:-1])
