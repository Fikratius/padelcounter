"""Synthetic camera stream checks. No rendered positions or scores."""
import unittest

from .plai_ray_angular import forecast
from .test_plai_ray_range import stream


def single(fps=30, side=1):
    rows = stream(fps, side)
    for p in rows:
        p['candidates'].pop()
    return rows


class AngularTests(unittest.TestCase):
    def test_one_camera_no_depth(self):
        for fps, side in [(30, -1), (50, 1)]:
            src = single(fps, side)
            out = list(forecast(src))
            self.assertTrue(out)
            for row in out:
                self.assertTrue(row['monoTarget'])
                self.assertEqual(row['side'], side)
                self.assertNotIn('xyz', row)
                self.assertNotIn('winner', row)
                self.assertFalse(row['confirmed'] or row['scoreEligible'])
                self.assertNotIn(row['observationId'], row['supportIds'])
                self.assertGreaterEqual(len(row['supportIds']), 4)
                self.assertLessEqual(row['readyAt']-row['t'], .300001)

    def test_prefix_and_frame_context(self):
        src = single()
        want = list(forecast(src))
        for n, p in enumerate(src):
            p.update(players='ignored', xyz=[0., 0., 0.])
            self.assertEqual(list(forecast(src[:n+1])),
                             [r for r in want if r['readyAt'] <= p['readyAt']])

    def test_never_mixes_cameras(self):
        out = list(forecast(stream()))
        self.assertTrue(out)
        self.assertEqual(len(out), len({r['t'] for r in out}))
        for row in out:
            tag = row['observationId'].split('/')[-1]
            self.assertTrue(all(k.split('/')[-1] == tag for k in row['supportIds']))

    def test_static_or_missing(self):
        src = single()
        src[6]['candidates'] = []
        self.assertNotIn(.2, [r['t'] for r in forecast(src)])
        for packet in src:
            for ray in packet['candidates']:
                ray['direction'] = [1., .01, .03]
        self.assertEqual(list(forecast(src)), [])

    def test_clocks_and_rays(self):
        for change in (dict(provenance='estimate'), dict(readyAt=12.),
                       dict(xyz=[5., 15., 2.]), dict(direction=[0., 0., 0.])):
            src = single()
            src[0]['candidates'][0].update(change)
            with self.assertRaises(ValueError):
                list(forecast(src))
        p = single()[0]
        with self.assertRaises(ValueError):
            list(forecast([p, p]))
        self.assertFalse(list(forecast(stream(delay=.45))))


if __name__ == '__main__':
    unittest.main()
