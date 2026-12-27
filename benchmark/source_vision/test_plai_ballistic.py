"""Synthetic source-only tests. Run with python -m unittest benchmark.source_vision.test_plai_ballistic."""
import unittest

import numpy as np

if __package__:
    from .plai_ballistic import Camera, fit, physical, recover, tracks
else:
    from plai_ballistic import Camera, fit, physical, recover, tracks


class FlightTest(unittest.TestCase):
    def setUp(self):
        # Independent forward projection: X in the source increases to the
        # right, scene X to the left. Both have Y increasing down court.
        self.camera = Camera(dict(C=[4., -1., 3.], R=[[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                                  f=900., c=[960, 540], k1=-.05))
        t = self.t = np.arange(24)/30
        x = 1.5 + 6*t
        y = 6 + 8*t
        z = 1.2 + 4*t - 4.905*t*t
        self.truth = np.column_stack((10-x, y, z))
        uv = np.column_stack((x-4, 3-z))/(y+1)[:, None]
        self.pixels = 450 * uv * (1-.05*(uv**2).sum(axis=1, keepdims=True)) + [480, 270]
        self.uv = self.camera.rays(self.pixels)
        self.scene = {"positions": [[s, None] for s in t]}
        self.data = dict(schema="court-pixels-v1", featureWidth=960, mask=[0, 0, .35, .28],
                         audioUsed=False, overlayMasked=True, rear=[],
                         rows=[[s, [], [], [[a, b, 12, 116, 60]]] for s, (a, b) in zip(t, self.pixels)])

    def test_gravity_scale_and_axes(self):
        xyz, rms, _ = fit(self.camera, self.t, self.uv)
        self.assertLess(rms, 1e-6)
        np.testing.assert_allclose(xyz, self.truth, atol=1e-6)

    def test_no_gap_filling_or_overwrite(self):
        original = self.truth[2].tolist()
        original[2] += .01
        self.scene["positions"][2][1] = original
        self.data["rows"][12][3] = []
        rows = recover(self.scene, self.camera, [self.data])["positions"]
        self.assertEqual(len(rows), len(self.t))
        self.assertEqual(rows[2][1], original)
        self.assertIsNone(rows[12][1])
        self.assertIsNone(self.scene["positions"][10][1])
        np.testing.assert_allclose(rows[10][1], self.truth[10], atol=1e-6)

    def test_native_resolution_and_mask(self):
        self.data["rows"] = [[s, [], [], []] for s in self.t]
        self.data["rear"] = [[s, [[2*a, 2*b, 39, 8]]] for s, (a, b) in zip(self.t, self.pixels)]
        rows = recover(self.scene, self.camera, [self.data])["positions"]
        np.testing.assert_allclose(rows[9][1], self.truth[9], atol=1e-6)
        self.data["rear"] = [[s, [[100+300*s, 200, 60, 8]]] for s in self.t]
        self.assertEqual(tracks(self.data), [])
        self.data["rear"] = [[s, [[1310+300*s, 85, 60, 8]]] for s in self.t]
        self.assertEqual(tracks(self.data), [])

    def test_no_evidence_or_ambiguity(self):
        self.assertIsNone(fit(self.camera, self.t[:9], self.uv[:9]))
        self.assertIsNone(fit(self.camera, self.t, np.zeros_like(self.uv)))
        self.assertIsNone(fit(self.camera, self.t, np.column_stack((self.t, self.t))))
        self.uv[10] += .08
        self.assertIsNone(fit(self.camera, self.t, self.uv))
        self.assertIsNone(fit(self.camera, self.t + (self.t > .3)*.06, self.uv))

    def test_disagreeing_tracks(self):
        # Two equally supported trajectories at the same timestamps.
        # Mirror the image around its optical centre.
        second = {**self.data, "rows": [
            [s, [], [], [[960-a, b, 12, 116, 60]]] for s, (a, b) in zip(self.t, self.pixels)
        ]}
        rows = recover(self.scene, self.camera, [self.data, second])["positions"]
        self.assertIsNone(rows[1][1])
        self.assertIsNone(rows[-1][1])

    def test_net_and_glass(self):
        self.assertFalse(physical(np.array([[5., 9.9, .7], [5., 10.2, .6]])))
        self.assertFalse(physical(np.array([[5., 9., 1.], [10.1, 9., 2.]])))
        self.assertFalse(physical(np.array([[5., 9., 1.], [5., 9., -.2]])))

    def test_reject_unmasked_or_audio(self):
        for field in [{"audio": []}, {"audioUsed": True}, {"overlayMasked": False},
                      {"mask": []}, {"featureWidth": 1920}]:
            with self.assertRaises(ValueError):
                tracks({**self.data, **field})


if __name__ == "__main__":
    unittest.main()
