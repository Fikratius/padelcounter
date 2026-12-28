"""Analytic offline-control fixtures, no recording or score required."""
import copy
import unittest

import numpy as np

from .plai_scene_tail import Camera, POSE, bridge, consistency, extend, project, rebound


class TailTests(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(POSE)
        t = np.arange(22) / 30
        self.path = np.array([6., 9., 1.55]) + t[:, None] * [1., -6., 2.]
        self.path[:, 2] -= 4.905 * t**2
        dt = np.arange(-8, 9) / 30
        self.dt = dt
        self.bounce = (np.array([5., 6., .035])
                       + np.minimum(0, dt[:, None]) * [2., 6., -4.5]
                       + np.maximum(0, dt[:, None]) * [1.66, 4.98, 3.4])
        self.bounce[:, 2] -= 4.905 * dt**2
        self.cue = dict(frame=8, t=8/30, bounceSide='near', provenance='source_floor_candidate',
                        scoreEligible=False, supportFrames=list(range(17)))

    def data(self, path, anchors=(), missing=()):
        tracks = [dict(frame=i, t=i/30, x=x, y=y, scoreEligible=False,
                       provenance='source_candidate')
                  for i, (x, y) in enumerate(project(self.cam, path)) if i not in missing]
        scene = dict(source='PLAI', synthetic=True, physicalCapture=False, offline=True,
                     scoreEligible=False, calibrationCertified=False, coverage={},
                     provenance=['original' if i in anchors else None for i in range(len(path))],
                     positions=[[.066+i/30, p.tolist() if i in anchors else None]
                                for i,p in enumerate(path)])
        return scene, tracks

    def test_continuation_on_measured_rays_only(self):
        scene, tracks = self.data(self.path, anchors=range(3,12))
        initial = copy.deepcopy(scene)
        out = extend(scene, tracks, [])
        self.assertEqual(scene, initial)
        self.assertEqual(out['positions'][3:12], initial['positions'][3:12])
        self.assertEqual(out['coverage']['continuationPositions'], 13)
        self.assertEqual(out['coverage']['interpolatedPositions'], 0)
        np.testing.assert_allclose([p for t,p in out['positions']], self.path, atol=1e-4)
        self.assertFalse(out['scoreEligible'] or out['physicalCapture'])
        self.assertTrue(out['offline'] and out['synthetic'])

    def test_unsupported_outgoing_tail_is_not_extrapolated(self):
        scene, tracks = self.data(self.path, anchors=range(10), missing=range(10,15))
        self.assertEqual(extend(scene, tracks, [])['positions'], scene['positions'])

    def test_bounded_interpolation_and_provenance(self):
        scene, tracks = self.data(self.path, anchors=[i for i in range(22) if i not in (6,7)],
                                  missing=[6,7])
        out = extend(scene, tracks, [])
        self.assertEqual(out['provenance'][6:8], ['interpolated'] * 2)
        self.assertEqual(out['coverage']['sourcePositions'], 20)
        self.assertEqual(out['coverage']['renderedPositions'], 22)
        np.testing.assert_allclose([p for t,p in out['positions']], self.path, atol=1e-4)
        with self.assertRaises(ValueError):
            extend(out, tracks, [])

    def test_ambiguous_long_gap_remains_missing(self):
        scene, tracks = self.data(self.path, anchors=[i for i in range(22) if not 6<=i<12],
                                  missing=range(6,12))
        self.assertEqual(extend(scene, tracks, [])['positions'], scene['positions'])

    def test_do_not_bridge_through_low_net(self):
        t = np.arange(5)/30
        p = np.array([5.,9.5,.43]) + t[:,None]*[0.,7.,1.]
        p[:,2] -= 4.905*t*t
        px = project(self.cam,p)
        px[2] = np.nan
        p[2] = np.nan
        self.assertEqual(bridge(self.cam,t,px,self.cam.rays(px),p),{})

    def test_rebound_requires_two_sided_measurements(self):
        scene, tracks = self.data(self.bounce)
        out = extend(scene, tracks, [self.cue])
        self.assertGreater(out['coverage']['reboundPositions'], 10)
        np.testing.assert_allclose([p for t,p in out['positions']], self.bounce, atol=1e-4)
        uv = self.cam.rays(project(self.cam, self.bounce))
        self.assertIsNone(rebound(self.cam, self.dt[:10], uv[:10]))
        self.assertEqual(extend(scene, tracks, [])['coverage']['renderedPositions'], 0)

    def test_reversed_contact_and_bad_pixel(self):
        uv = self.cam.rays(project(self.cam, self.bounce))
        self.assertIsNone(rebound(self.cam, self.dt, uv[::-1]))
        uv[7] += .14
        self.assertIsNone(rebound(self.cam, self.dt, uv))

    def test_no_assumed_side_or_score(self):
        scene, tracks = self.data(self.bounce)
        a = extend(scene, tracks, [self.cue])
        b = extend(scene, tracks, [dict(self.cue, bounceSide='far')])
        self.assertEqual(a,b)
        for bad in [dict(self.cue, provenance='scoreboard'),
                    dict(self.cue, scoreEligible=True),
                    dict(self.cue, supportFrames=[2,23]),
                    dict(self.cue, t=np.nan)]:
            with self.assertRaises(ValueError):
                extend(scene, tracks, [bad])

    def test_bad_source_or_missing_anchor_observation(self):
        scene, tracks = self.data(self.path, anchors=range(8))
        with self.assertRaises(ValueError):
            extend(scene, tracks[1:], [])
        for bad in [dict(tracks[0], x=185., y=84.),
                    dict(tracks[0], x=699., y=50.),
                    dict(tracks[0], t=1.),dict(tracks[0], provenance='prediction')]:
            with self.assertRaises(ValueError):
                extend(scene, [bad]+tracks[1:], [])
        with self.assertRaises(ValueError):
            extend(dict(scene, synthetic=False), tracks, [])

    def test_repeatability(self):
        scene, tracks = self.data(self.path, anchors=range(len(self.path)))
        audit = consistency(scene, tracks, [])
        self.assertEqual(audit['hiddenDepth'],4)
        self.assertEqual(audit['hiddenDepthAndPixel'],2)
        self.assertEqual(audit['measured']['within35cm'],4)
        self.assertEqual(audit['interpolated']['within35cm'],2)
        self.assertFalse(audit['physicalReference'] or audit['scoreEligible'])


if __name__ == '__main__':
    unittest.main()
