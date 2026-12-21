"""Both ends of one fixed PARI camera. No game, scoring or timing fixtures."""
import unittest

import numpy as np

from .physics import _advance, _floor_time, _to_plane
from .recover_serves import recover
from .serve_fit import fit_serve, project


def _observations(far, left=True, clock=100.):
    """Only the larger end of the ball track is visible to the colour filter."""
    x, y = (4. if left else 6.), (18. if far else 2.)
    p = (x, y, .78)
    v = (4. if left else -4., -16. if far else 16., 3.6)
    drag = .24
    cross = _to_plane(y, v[1], 10., drag)
    floor = _floor_time(p, v, drag)
    ts = np.arange(0., floor, 1/30)
    uv = project([_advance(p, v, t, drag)[0] for t in ts])
    rows, rear, track = [], [], []
    for t, (u, w) in zip(ts+clock, np.round(uv, 1)):
        # A tiny desaturated ball is visible only in the native 1080p crop.
        native = w < 90  # native[:180] at twice the feature resolution
        rows.append([t, [], [], [] if native else [[u, w, 10, 110, 80, 0]]])
        rear.append([t, [[2*u, 2*w, 65, 21]] if native else []])
        if w >= (116 if far else 140):
            track.append([t, u, w, 110, 80])
    raw = dict(schema='court-pixels-v1', featureWidth=960, mask=[0, 0, .301, .235],
               rear=rear, rows=rows)
    # Player measurements store 20-y. Ball and model coordinates use y.
    foot = [3.55 if left else 6.45, 18.2 if far else 1.8]
    ready = [[foot[0], 20-foot[1]], [10-x, 7. if far else 13.],
             [2., y], [8., y]]
    feet = [[clock+dt, ready] for dt in (-1., -.6, -.2)]
    scene = dict(start=clock, end=clock+1, positions=[[clock+t, None] for t in ts])
    return scene, raw, feet, [track], foot, cross+clock, floor+clock


class BidirectionalServes(unittest.TestCase):
    def test_both_ends_and_diagonals_with_the_same_projection(self):
        for far in (False, True):
            for left in (False, True):
                with self.subTest(far=far, left=left):
                    scene, raw, feet, tracks, foot, cross, floor = _observations(far, left)
                    recovered, report = recover(scene, raw, feet, tracks)
                    flight, = report['flights']
                    self.assertEqual(flight['direction'], 'far_to_near' if far else 'near_to_far')
                    np.testing.assert_allclose(flight['foot'], foot)
                    self.assertAlmostEqual(flight['crossing_t'], cross, delta=.025)
                    self.assertAlmostEqual(flight['bounce_t'], floor, delta=.025)
                    self.assertGreater(flight['inliers'], 2*len(tracks[0]))
                    xyz = np.array([p for t, p in recovered['positions']])
                    self.assertTrue(np.all(np.diff(xyz[:, 1]) * (-1 if far else 1) > 0))
                    self.assertLess((xyz[0, 0]-5)*(xyz[-1, 0]-5), 0.)
                    self.assertLess((xyz[0, 1]-10)*(xyz[-1, 1]-10), 0.)

    def test_far_recovery_needs_support_before_and_after_the_net(self):
        scene, raw, feet, tracks, _, cross, _ = _observations(True)
        self.assertGreater(tracks[0][0][0], cross)
        self.assertEqual(recover(scene, raw, feet, [tracks[0][:3]])[1]['flights'], [])
        # Recover through two missing frames, but never bridge a long gap.
        for row in raw['rear'][8:10]:
            row[1] = []
        flight, = recover(scene, raw, feet, tracks)[1]['flights']
        self.assertLess(flight['start'], cross)
        self.assertAlmostEqual(flight['crossing_t'], cross, delta=.025)
        raw['rear'][10][1] = []
        self.assertEqual(recover(scene, raw, feet, tracks)[1]['flights'], [])

    def test_incompatible_or_stale_formation(self):
        for far in (False, True):
            scene, raw, feet, tracks, *_ = _observations(far)
            for invalid in (_observations(not far)[2], feet[-1:],
                            [[t-2, row] for t, row in feet],
                            [[t, row[:-1]] for t, row in feet]):
                self.assertEqual(recover(scene, raw, invalid, tracks)[1]['flights'], [])

    def test_far_ball_cannot_pass_through_the_net(self):
        ts = np.arange(22)/30
        # The centre of this hypothetical ball is only 0.65 m high at the net.
        uv = project([_advance((4., 18., .78), (4., -16., 2.4), t, .24)[0] for t in ts])
        self.assertIsNone(fit_serve(np.c_[ts, uv], [3.55, 18.2]))

    def test_no_predicted_floor_beyond_either_back_wall(self):
        ts = np.arange(28)/30
        for far in (False, True):
            with self.subTest(far=far):
                p = (4., 18. if far else 2., .78)
                v = (4., -21. if far else 21., 4.1)
                uv = project([_advance(p, v, t, .225)[0] for t in ts])
                fit = fit_serve(np.c_[ts, uv], [3.55, 18.2 if far else 1.8])
                self.assertIsNotNone(fit.crossing_t)
                self.assertIsNone(fit.bounce_t)
                self.assertEqual(fit.sample([1.]), [None])
