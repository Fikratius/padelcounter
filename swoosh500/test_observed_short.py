"""Offline flight reacquisition with missed anchor exposures."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

from .plai_flash_scene import project
from .plai_observed_tail import refine
from .test_measured_gap import example


def sparse_flight():
    """Two sparse edges, each with a genuine independent source track."""
    cam, _, scene, _ = example(width=14)
    t = (np.arange(27) - 10)[:, None] / 30
    p = np.array([5.0, 15.0, 1.5]) + t * [6.0, 1.0, 0.0] - t**2 * [0.0, 0.0, 4.905]
    spots = [[(x, y, 0.9)] for x, y in project(cam, p)]
    for i, row in enumerate(scene["positions"]):
        if i in (4, 6, 23, 25):
            row[1] = scene["provenance"][i] = None
            scene["coverage"]["renderedPositions"] -= 1
            spots[i] = []
        elif row[1] is not None:
            row[1] = p[i].tolist()
    return cam, p, scene, spots


class SparseFlightTest(TestCase):
    def test_both_edges_are_real_measurements(self):
        cam, p, scene, spots = sparse_flight()
        x, y, c = spots[8][0]
        spots[8] = [(x + 0.3, y, c)]
        before = deepcopy(scene)
        rows = refine(cam, scene, spots)
        self.assertEqual(set(rows), {8, 9, 20, 21})
        for i, (q, kind, d) in rows.items():
            self.assertEqual(kind, "short")
            self.assertEqual(scene["provenance"][i], "observed_tail_short")
            self.assertEqual(d[:3], spots[i][0])
            np.testing.assert_allclose(project(cam, q[None])[0], d[:2], atol=1e-5)
        self.assertGreater(np.linalg.norm(p[8] - rows[8][0]), 0.001)
        for i, row in enumerate(before["positions"]):
            if i not in rows:
                self.assertEqual(row, scene["positions"][i])
                self.assertEqual(before["provenance"][i], scene["provenance"][i])
        self.assertEqual(scene["coverage"]["observedTailRays"], 4)
        self.assertFalse(scene["scoreEligible"])

    def test_sparse_track_needs_two_fresh_consecutive_unambiguous_exposures(self):
        for case in ("missing", "tie", "shift", "weak", "repeat", "bad_anchor"):
            with self.subTest(case=case):
                cam, _, scene, spots = sparse_flight()
                for i, sign in ((8, 1), (21, -1)):
                    if case == "missing":
                        spots[i + sign] = []
                    elif case == "tie":
                        spots[i] *= 2
                    elif case == "shift":
                        spots[i] = spots[i + 3 * sign]
                    elif case == "weak":
                        for j in (i, i + sign):
                            spots[j] = [(*spots[j][0][:2], 0.2)]
                    elif case == "repeat":
                        spots[i + sign] = spots[i]
                    else:
                        spots[i - sign] = []
                self.assertFalse(refine(cam, scene, spots))

    def test_inconsistent_anchor_depth_blocks_recovery(self):
        cam, p, scene, spots = sparse_flight()
        for i in (5, 24):
            # Leave every bearing unchanged while shifting range off the arc.
            scene["positions"][i][1] = (
                cam.center + 1.05 * (p[i] - cam.center)
            ).tolist()
        self.assertFalse(refine(cam, scene, spots))
