"""Regression tests for the PARI monocular serve inversion. No match data."""
import json
import unittest
import numpy as np
from .physics import G, R, _advance, _floor_time, _q, _to_plane
from .serve_fit import fit_serve, project


class ServeFitTests(unittest.TestCase):
    def setUp(self):
        p, v, drag = (4., 2., .68), (4., 18., 2.8), .24
        self.foot = [3.55, 1.8]
        self.flight = _floor_time(p, v, drag)
        self.cross = _to_plane(p[1], v[1], 10., drag)
        times = np.arange(0., self.flight, 1/30)
        self.truth = np.array([_advance(p, v, t, drag)[0] for t in times])
        self.track = np.c_[times+101., project(self.truth)]

    def test_world_convention(self):
        # Independent reference from rig_pari_camera.js in camera coordinates.
        np.testing.assert_allclose(project([[4., 2., .68], [6., 16., .0325]]),
                                   [[369.07417, 392.70656], [482.81271, 86.58740]],
                                   rtol=0., atol=1e-5)

    def test_occluded_racket_and_pixel_outlier(self):
        track = self.track.copy()
        track[:, 1:] += np.random.default_rng(42).normal(0., 1.1, (len(track), 2))
        track[9, 1:] += 35.
        fit = fit_serve(track[2:], self.foot)
        self.assertEqual(fit.inliers, len(track)-3)
        self.assertLess(fit.rmse, 2.)
        self.assertAlmostEqual(fit.crossing_t-101., self.cross, delta=.055)
        self.assertAlmostEqual(fit.bounce_t-101., self.flight, delta=.065)
        self.assertGreater(fit.confidence, .5)
        self.assertLessEqual(fit.confidence, 1.)
        self.assertTrue(json.loads(json.dumps(fit.as_dict()))['bounce_is_prediction'])
        self.assertEqual(fit.sample([101., fit.end+.01, fit.bounce_t]), [None]*3)
        self.assertIsNotNone(fit.sample([track[9, 0]])[0])

    def test_noisy_service_flights(self):
        # Vary initial geometry, direction, spin-independent drag and the
        # duration for which the racket occludes the first samples.
        rng = np.random.default_rng(108)
        errors = []
        total = 0
        for i in range(100):
            p = rng.uniform([1., 1.6, .5], [4.5, 3., 1.05])
            floor = np.array([rng.uniform(5.5, 9.), rng.uniform(13., 16.9), R])
            foot = p[:2]-rng.uniform([.25, .1], [.8, .4])
            if i % 2:
                p[0], floor[0], foot[0] = 10-p[0], 10-floor[0], 10-foot[0]
            flight = rng.uniform(.72, 1.13)
            drag = rng.uniform(.14, .31)
            q = _q(flight, drag)
            v = (floor-p+[0, 0, G*(flight-q)/drag])/q
            cross = _to_plane(p[1], v[1], 10., drag)
            if _advance(p, v, cross, drag)[0][2] < 1:
                continue
            total += 1
            ts = np.arange(rng.uniform(0., .12), flight, 1/30)
            uv = project([_advance(p, v, t, drag)[0] for t in ts])
            fit = fit_serve(np.c_[ts, uv+rng.normal(0., 1.1, uv.shape)], foot)
            if fit and fit.bounce_t is not None:
                errors.append([abs(fit.crossing_t-cross), abs(fit.bounce_t-flight)])
        self.assertGreater(total, 70)
        self.assertGreaterEqual(len(errors), .90*total)
        self.assertTrue(np.all(np.percentile(errors, 90, axis=0) < .06))

    def test_no_terminal_extrapolation(self):
        fit = fit_serve(self.track[:12], self.foot)
        self.assertIsNone(fit.crossing_t)
        self.assertIsNone(fit.bounce_t)
        self.assertIsNone(fit.sample([self.track[12, 0]])[0])
        longer = fit_serve(self.track[:18], self.foot)
        self.assertIsNotNone(longer.crossing_t)
        self.assertIsNone(longer.bounce_t)
        self.assertGreater(longer.confidence, fit.confidence)

    def test_reject_long_gap_even_across_outliers(self):
        self.assertIsNone(fit_serve(np.delete(self.track, [6, 7, 8], axis=0), self.foot))
        self.track[6:9, 1:] += 30.
        self.assertIsNone(fit_serve(self.track, self.foot))

    def test_reject_invalid_or_incompatible_observations(self):
        for track in ([], self.track[:5], self.track[::-1], self.track[:, :2],
                      np.repeat(self.track[:1], 10, axis=0)):
            self.assertIsNone(fit_serve(track, self.foot))
        self.assertIsNone(fit_serve(self.track, [7., 1.8]))
        self.assertIsNone(fit_serve(self.track, [4., 17.]))
        self.track[2, 1] = np.nan
        self.assertIsNone(fit_serve(self.track, self.foot))

    def test_no_free_flight_through_net(self):
        # Synthetic impossible trajectory across y=10 at approximately 0.6 m.
        t = np.arange(0., .56, 1/30)
        xyz = [_advance((4., 2., .68), (4., 18., 2.18), u, .225)[0] for u in t]
        self.assertIsNone(fit_serve(np.c_[t, project(xyz)], self.foot))


if __name__ == '__main__':
    unittest.main()
