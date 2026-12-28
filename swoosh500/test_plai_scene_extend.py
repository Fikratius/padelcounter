"""Offline replay checks with synthetic pixels and analytic trajectories."""
import copy
import unittest

import numpy as np

from swoosh500.plai_flash_scene import Camera, POSE, project
from swoosh500.plai_scene_extend import accept, extend, verify


class SceneExtensionTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(POSE)
        self.t = np.arange(22)/30
        self.flight = np.array([6., 9., 1.55]) + self.t[:, None]*[1., -6., 2.]
        self.flight[:, 2] -= 4.905*self.t**2

    def data(self, path, anchors=(), omit=()):
        pixels = project(self.camera, path)
        tracks = [dict(frame=i, t=i/30, x=x, y=y, scoreEligible=False,
                       provenance="source_candidate") for i, (x, y) in enumerate(pixels)
                  if i not in omit]
        scene = dict(source="PLAI", synthetic=True, physicalCapture=False, offline=True,
                     scoreEligible=False, calibrationCertified=False, start=0, end=1,
                     positions=[[.066+i/30, p.tolist() if i in anchors else None]
                                for i, p in enumerate(path)])
        return scene, tracks

    def test_edges_preserve_anchors_and_missing_observations(self):
        # Use a short arc that cannot qualify for an independent 10-dot fit.
        scene, tracks = self.data(self.flight[:10], anchors=range(1, 7), omit=(7,))
        original = copy.deepcopy(scene)
        result = extend(scene, tracks)
        self.assertEqual(scene, original)
        self.assertEqual(result["positions"][1:7], original["positions"][1:7])
        self.assertEqual(result["positions"][7], original["positions"][7])
        self.assertEqual(result["coverage"]["edgePositions"], 3)
        self.assertIsNone(result["provenance"][7])
        for i in (0, 8, 9):
            self.assertEqual(result["provenance"][i], "edge")
            np.testing.assert_allclose(result["positions"][i][1], self.flight[i], atol=.0001)
        self.assertFalse(result["scoreEligible"] or result["physicalCapture"])

    def test_outlier_cuts_an_edge_and_edges_cannot_seed_infinite_prediction(self):
        scene, tracks = self.data(self.flight[:9], anchors=range(6))
        tracks[6]["x"] += 25
        self.assertEqual(extend(scene, tracks)["positions"], scene["positions"])
        # A physically plausible dot after a long gap is not a new anchor.
        scene, tracks = self.data(self.flight[:12], anchors=range(6), omit=(6, 7, 8, 9))
        self.assertEqual(extend(scene, tracks)["positions"], scene["positions"])

    def test_free_arc_with_no_stale_depth(self):
        scene, tracks = self.data(self.flight, omit=(7,))
        out = extend(scene, tracks)
        self.assertGreaterEqual(out["coverage"]["addedFlightPositions"], 15)
        for i, (_, p) in enumerate(out["positions"]):
            if p is not None:
                np.testing.assert_allclose(p, self.flight[i], atol=.001)
        self.assertIsNone(out["positions"][7][1])
        self.assertLess(out["coverage"]["maxReprojectionPx"], .1)

    def test_floor_recovery_requires_supported_cue_and_leaves_a_hole(self):
        t = np.arange(-8, 9)/30
        path = (np.array([5., 6., .035]) + np.minimum(0, t[:, None])*[2., 6., -4.5]
                + np.maximum(0, t[:, None])*[1.7, 5., 3.4])
        path[:, 2] -= 4.905*t*t
        scene, tracks = self.data(path, omit=(8,))
        cue = dict(frame=8, t=8/30, bounceSide="near", provenance="source_floor_candidate",
                   scoreEligible=False, supportFrames=[r["frame"] for r in tracks])
        result = extend(scene, tracks, [cue])
        self.assertGreater(result["coverage"]["addedFloorPositions"], 0)
        self.assertIsNone(result["positions"][8][1])
        for bad in [dict(cue, supportFrames=[8]), dict(cue, scoreEligible=True),
                    dict(cue, provenance="scoreboard"), dict(cue, frame=-1)]:
            with self.assertRaises(ValueError):
                extend(scene, tracks, [bad])

    def test_reject_non_observations_and_wrong_clocks(self):
        scene, tracks = self.data(self.flight, anchors=range(6))
        row = tracks[0]
        for bad in [dict(row, x=115., y=110.), dict(row, x=700., y=70.),
                    dict(row, t=.04), dict(row, scoreEligible=True),
                    dict(row, frame=-1), dict(row, provenance="inferred"),
                    dict(row, x=row["x"]+1)]:
            with self.assertRaises(ValueError):
                extend(scene, [bad]+tracks[1:])
        with self.assertRaises(ValueError):
            extend(scene, tracks[1:])
        with self.assertRaises(ValueError):
            extend(dict(scene, physicalCapture=True), tracks)
        with self.assertRaises(ValueError):
            extend(dict(scene, positions=list(reversed(scene["positions"]))), tracks)

    def test_empty_and_incompatible_joins(self):
        scene, _ = self.data(self.flight)
        self.assertEqual(extend(scene, [])["coverage"]["sourcePositions"], 0)
        base = np.array([[5., 9.9, .2], [np.nan]*3, [5., 10.3, .2]])
        # Both an impossible net crossing and an impossible speed must be rejected.
        for point in ([5., 10.1, .2], [3., 9.9, 1.]):
            self.assertEqual(accept(self.t[:3], base, {1: np.array(point)}), {})

    def test_cannot_reuse_estimates_as_new_anchors(self):
        original, tracks = self.data(self.flight, anchors=range(6))
        replay = extend(original, tracks)
        with self.assertRaises(ValueError):
            extend(replay, tracks)
        del replay["provenance"]
        with self.assertRaises(ValueError):
            extend(replay, tracks)

    def test_withheld_depth_audit_preserves_inputs(self):
        original, tracks = self.data(self.flight, anchors=range(len(self.t)))
        replay = extend(original, tracks)
        snapshot = copy.deepcopy(original)
        report = verify(original, replay, iter(tracks))
        self.assertEqual(snapshot, original)
        stats = report["selfConsistency"]
        self.assertEqual(stats["hidden"], len(self.t))
        self.assertGreater(stats["flight"]["restored"], 15)
        self.assertLess(stats["all"]["p95M"], .001)
        self.assertIsNone(stats["edge"]["p50M"])
        self.assertFalse(report["groundTruthUsed"] or report["scoreEligible"])
        replay["positions"][3][1][0] += .01
        with self.assertRaises(ValueError):
            verify(original, replay, tracks)
        empty, _ = self.data(self.flight)
        empty_report = verify(empty, extend(empty, []), [])
        self.assertEqual(empty_report["selfConsistency"]["all"]["restored"], 0)
        self.assertIsNone(empty_report["selfConsistency"]["all"]["maxM"])


if __name__ == "__main__":
    unittest.main()
