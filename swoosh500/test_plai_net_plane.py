import unittest

import numpy as np

from .plai_flash_scene import Camera, project
from .plai_net_plane import refine


def synthetic(vy=-12, vx=4, crossing=False, stop=True, x=5):
    cam = Camera(
        {
            "C": [5, 0, 4],
            "R": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
            "f": 700,
            "c": [960, 180],
        }
    )
    xyz = []
    for i in range(-15, 10):
        t = i / 30
        if i <= 0 or crossing:
            xyz.append(
                [
                    x + vx * t,
                    10 + vy * t,
                    (1.6 if crossing else 0.66) - 2.2 * t - 4.905 * t**2,
                ]
            )
        else:
            xyz.append([x + (0.1 if stop else vx) * t, 10, 0.66 - 0.066 * i])
    spots = [[(x, y, 0.8)] for x, y in project(cam, np.array(xyz))]
    scene = {
        "positions": [[i / 30, None] for i in range(len(xyz))],
        "provenance": [None] * len(xyz),
        "coverage": {},
    }
    return cam, scene, spots


class NetPlane(unittest.TestCase):
    def test_either_direction_observed_pixels_only(self):
        for vy in (-12, 9):
            cam, scene, spots = synthetic(vy)
            spots[14] = []
            spots[18] = []
            spots[12].insert(0, (444.0, 176.0, 0.95))
            edits = refine(cam, scene, spots, [])
            self.assertGreaterEqual(len(edits), 19)
            self.assertNotIn(14, edits)
            self.assertNotIn(18, edits)
            for i in edits:
                point = scene["positions"][i][1]
                self.assertLess((point[1] - 10) * vy, 0)
                self.assertAlmostEqual(
                    point[1], 10 + vy * min(0, i - 15) / 30, delta=0.04
                )
                pix = project(cam, np.array([point]))[0]
                np.testing.assert_allclose(pix, spots[i][-1][:2], atol=0.01)
            self.assertEqual(scene["coverage"]["renderedPositions"], len(edits))

    def test_no_stop_no_replacement(self):
        for options in [{"crossing": True}, {"vx": 0}, {"stop": False}]:
            cam, scene, spots = synthetic(**options)
            self.assertFalse(refine(cam, scene, spots, []))

    def test_interrupted_drop_or_missing_approach(self):
        for a, b in [(0, 10), (17, 25)]:
            cam, scene, spots = synthetic()
            spots[a:b] = [[] for _ in range(a, b)]
            self.assertFalse(refine(cam, scene, spots, []))

    def test_gravity_requires_player_support(self):
        cam, scene, spots = synthetic()
        for i in range(3, 10):
            scene["positions"][i][1] = [3, 6, 1.5]
            scene["provenance"][i] = "gravity_anchor"
        self.assertFalse(refine(cam, scene, spots, []))
        self.assertFalse(refine(cam, scene, spots, [[0.2, [[7, 6]]]]))
        self.assertTrue(refine(cam, scene, spots, [[0.2, [[3, 6]]]]))
        self.assertEqual(scene["coverage"]["gravityAnchors"], 0)

    def test_two_opposing_falls_at_separate_locations_are_ambiguous(self):
        for order in (1, -1):
            cam, scene, left = synthetic(-9, x=4.2)
            _, _, right = synthetic(9, x=5.8)
            spots = [(a + b)[::order] for a, b in zip(left, right, strict=True)]
            self.assertFalse(refine(cam, scene, spots, []))
            self.assertEqual(scene["coverage"]["renderedPositions"], 0)

    def test_player_cannot_displace_an_independent_gravity_track(self):
        for count, offset in ((3, 4), (5, 4), (3, 1)):
            cam, scene, spots = synthetic()
            for i in range(3, 10):
                scene["positions"][i][1] = [3 if i < 3 + count else 3 + offset, 6, 1.5]
                scene["provenance"][i] = "gravity_anchor"
            self.assertFalse(refine(cam, scene, spots, [[0.2, [[3, 6]]]]))
            self.assertEqual(scene["coverage"]["gravityAnchors"], 7)

    def test_misaligned_source(self):
        cam, scene, spots = synthetic()
        with self.assertRaises(ValueError):
            refine(cam, scene, spots[:-1], [])
        scene["positions"][1][0] += 0.1
        with self.assertRaises(ValueError):
            refine(cam, scene, spots, [])
