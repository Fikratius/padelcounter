"""Independent oblique flights, distractors, rebounds and trace loss."""

import unittest

import numpy as np

from .plai_flash_scene import project
from .plai_net_glide import player_artifact
from .plai_net_plane import refine
from .test_plai_net_plane import synthetic


def strike(vy=-10, direction=1, slide=0.14, z=0.76):
    cam, scene, spots = synthetic()
    pts = []
    for i in range(-15, 10):
        t = i / 30
        if i <= 0:
            pts.append(
                [5 + direction * (0.8 + 10 * t), 10 + vy * t, z - 5 * t - 4.905 * t * t]
            )
        else:
            pts.append(
                [
                    5 + direction * (0.8 + slide * i),
                    10,
                    z - 0.125 * i if i <= 5 else 0.04 + 0.155 * (i - 6),
                ]
            )
    for i, (x, y) in enumerate(project(cam, np.asarray(pts))):
        spots[i] = [] if i in (5, 10, 15) else [(x, y, 0.82)]
    return cam, scene, spots


class Oblique(unittest.TestCase):
    def test_refit_and_missing_contact_both_directions(self):
        for vy in [-12, -8, 10]:
            for side in [-1, 1]:
                with self.subTest(vy=vy, side=side):
                    cam, scene, spots = strike(vy, side)
                    edits = refine(cam, scene, spots, [])
                    self.assertGreaterEqual(len(edits), 14)
                    self.assertFalse(edits.intersection({5, 10, 15, 21, 22, 23, 24}))
                    for i in edits:
                        xyz = scene["positions"][i][1]
                        self.assertLess((xyz[1] - 10) * vy, 0)
                        self.assertAlmostEqual(
                            xyz[1], 10 + vy * min(i - 15, 0) / 30, delta=0.04
                        )
                        np.testing.assert_allclose(
                            project(cam, np.array([xyz]))[0], spots[i][0][:2], atol=0.01
                        )

    def test_no_bounce_or_braking_or_below_tape_evidence(self):
        for kwargs in [{"slide": 0.28}, {"slide": -0.13}, {"z": 1.2}]:
            self.assertFalse(refine(*strike(**kwargs), []))
        for missing in [[22], [23], [12, 13, 14], list(range(9))]:
            cam, scene, spots = strike()
            for i in missing:
                spots[i] = []
            self.assertFalse(refine(cam, scene, spots, []))

    def test_unrelated_ball_protected_inside_and_beside_flight(self):
        for i in (2, 5, 12, 15, 17, 21):
            cam, scene, spots = strike()
            scene["positions"][i][1] = [3.0, 4.0, 1.0]
            scene["provenance"][i] = "bearing_with_depth_prior"
            self.assertFalse(refine(cam, scene, spots, []))
            self.assertEqual(scene["positions"][i][1], [3.0, 4.0, 1.0])

    def test_only_displace_slow_foot_motion_with_tracking_and_flight(self):
        for speed, offset, accept in [
            (3.0, 0, True),
            (0.0, 0, False),
            (7.0, 0, False),
            (-3.0, 0, False),
            (3.0, 1.0, False),
        ]:
            cam, scene, spots = strike()
            people = [[0.0, [[5.0, 3.0]]], [4 / 30, [[5.0, 3.0]]]]
            for i in range(6):
                scene["positions"][i][1] = [
                    5.0 + offset,
                    3.39 + (5 - i) * speed / 30,
                    0.08,
                ]
                scene["provenance"][i] = "bearing_with_depth_prior"
            self.assertEqual(
                player_artifact(cam, scene["positions"], people, 2), accept
            )
            self.assertFalse(refine(cam, scene, [[] for _ in spots], people))
            self.assertFalse(refine(cam, scene, spots, people[:1]))
            self.assertEqual(bool(refine(cam, scene, spots, people)), accept)
