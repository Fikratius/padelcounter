"""Synthetic stereo, withholding and bounded release tests."""
import unittest

import numpy as np

from .plai_ray_range import forecast, RangeTracker


def position(t, side):
    u = t-.2
    return np.array([4.7-1.2*u, 10+side*(5.4-10*u), 1.3+2*u-4.905*u*u])


def stream(fps=50, side=1, baseline=.12, delay=.20):
    packets = []
    for i in range(fps // 2):
        t = i/fps
        rays = []
        target = (position(t, side)-[5, 10, 0])[[1, 0, 2]]
        for j in (-1, 1):
            origin = [.015, j*baseline/2, .76]
            d = target-origin
            rays.append(dict(camera=f'{side}:{j}', side=side, origin=origin,
                             direction=(d/np.linalg.norm(d)).tolist(), angularSigma=.0014,
                             observationId=f'{side}/{i}/{j}', readyAt=t+delay,
                             provenance='input_ray'))
        packets.append(dict(t=t, candidates=rays, readyAt=t+delay))
    return packets


class RayRangeTests(unittest.TestCase):
    def test_geometry_distances_and_fps(self):
        for fps, side, baseline in [(30, -1, .24), (50, 1, .12)]:
            with self.subTest(fps=fps):
                packets = stream(fps, side, baseline)
                i = fps//5
                packets[i]['candidates'].pop()
                row = next(q for q in forecast(packets) if q['t'] == .2)
                self.assertEqual(row['method'], 'flight')
                self.assertEqual(row['travelSign'], -side)
                np.testing.assert_allclose(row['xyz'], position(.2, side), atol=1.e-7)
                np.testing.assert_allclose(row['velocity'], [-1.2, -10*side, 2.], atol=1.e-7)
                self.assertAlmostEqual(row['distanceToNetM'], 5.4)
                self.assertAlmostEqual(row['cameraRangeM'][0],
                                       np.linalg.norm([5.4*side-.015, -.3+baseline/2, .54]))
                self.assertEqual(len(row['observationIds']), 1)
                self.assertTrue(set(row['supportIds']).isdisjoint(row['observationIds']))
                self.assertFalse(row['scoreEligible'] or row['confirmed'] or row['observed'])

    def test_alternating_angular_noise_does_not_shrink_depth(self):
        packets = stream()
        # Common horizontal jitter leaves the inter-camera disparity intact.
        # Unnormalised point-to-ray least squares can explain the jitter by
        # erroneously bringing the entire flight much closer to the cameras.
        for i, p in enumerate(packets):
            for ray in p['candidates']:
                ray['direction'][1] += .003*(-1)**i
                ray['angularSigma'] = .003
        packets[10]['candidates'].pop()
        row = next(q for q in forecast(packets) if q['t'] == .2)
        self.assertLess(abs(row['distanceToNetM']-5.4), .15)

    def test_prefix_invariance_and_readiness(self):
        packets = stream(30)
        out = list(forecast(packets))
        self.assertTrue(out)
        by_id = {r['observationId']: r['readyAt'] for p in packets for r in p['candidates']}
        for r in out:
            self.assertLessEqual(r['readyAt']-r['t'], .500001)
            self.assertLessEqual(max(by_id[k] for k in r['observationIds']+r['supportIds']),
                                 r['readyAt'])
        for n in range(1, len(packets)):
            self.assertEqual(list(forecast(packets[:n])),
                             [r for r in out if r['readyAt'] <= packets[n-1]['readyAt']])
        self.assertEqual(list(forecast(stream(delay=.45))), [])

    def test_ignore_player_and_game_fields(self):
        src = stream()
        want = list(forecast(src))
        for p in src:
            p.update(players='unused', xyz=[9, 9, 9], score='unused')
        self.assertEqual(want, list(forecast([dict(schema='swoosh-rays-v1'), *src])))

    def test_no_monocular_run_or_coincident_baseline(self):
        src = stream()
        for p in src:
            p['candidates'].pop()
        self.assertEqual(list(forecast(src)), [])
        self.assertEqual(list(forecast(stream(baseline=0.))), [])

    def test_never_invent_missing_ambiguous_or_inconsistent_measurement(self):
        for issue in ('missing', 'twoSides', 'duplicateCamera', 'outlier'):
            packets = stream()
            rays = packets[10]['candidates']
            if issue == 'missing':
                rays.clear()
            elif issue == 'twoSides':
                rays[1] = stream(side=-1)[10]['candidates'][1]
            elif issue == 'duplicateCamera':
                rays[1] = dict(rays[0], observationId='other')
            else:
                rays.pop()
                rays[0]['direction'] = [1., .7, 0.]
            self.assertNotIn(.2, [p['t'] for p in forecast(packets)])

    def test_single_pair_cannot_supply_velocity(self):
        packets = stream(baseline=.30)
        for i, p in enumerate(packets):
            if i != 10:
                p['candidates'] = []
        row, = forecast(packets)
        self.assertEqual(row['method'], 'pair')
        self.assertIsNone(row['velocity'])
        self.assertIsNone(row['travelSign'])
        np.testing.assert_allclose(row['xyz'], position(.2, 1), atol=1.e-7)

    def test_bad_inputs_and_clocks(self):
        for change in (dict(observationId='1/0/1'), dict(origin=[1., 0., 0.]),
                       dict(provenance='prediction'), dict(readyAt=10.),
                       dict(direction=[0., 0., 0.]), dict(angularSigma=float('nan')),
                       dict(xyz=[0., 0., 0.])):
            src = stream()
            src[1]['candidates'][0].update(change)
            with self.assertRaises(ValueError):
                list(forecast(src))
        tracker = RangeTracker()
        tracker.push(stream()[0])
        with self.assertRaises(ValueError):
            tracker.push(stream()[0])


if __name__ == '__main__':
    unittest.main()
