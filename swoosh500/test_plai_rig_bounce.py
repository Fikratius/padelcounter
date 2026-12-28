"""Independent angular-contact and causality checks. No match files."""
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_rig_bounce import detect, forecast, sample, LOOK


def bearing(side, lens, t, i, elevation):
    vec = (side, (.06 if lens == 0 else -.06)/6, elevation)
    return dict(camera=f'{side}:{lens}', side=side,
                origin=[.075 if side > 0 else .015, .06 if lens else -.06, .76],
                direction=[d/hypot(*vec) for d in vec], angularSigma=.002,
                observationId=f'{i}/{side}/{lens}', provenance='input_ray', readyAt=t+.2)


def sequence(side=1, stereo=False, fps=30):
    yield dict(schema='swoosh-rays-v1', matchId='fixture', clockId='twin-pixels',
               fps=fps, mountSide=1, firstServerSide=1, nearTeam=0,
               start=0., format='golden', setsToWin=2)
    for i in range(5*fps):
        t = i/fps
        rays = []
        if .65 <= t <= 2.06:
            dt = t-1.
            if dt < 0:
                z = -5*dt - 4.905*dt**2
            elif dt <= .8:
                z = 4.905*dt*(.8-dt)
            else:
                z = 4.905*(dt-.8)*(1.36-dt)
            rays = [bearing(side, k, t, i, (z-.7275)/6)
                    for k in range(2 if stereo else 1)]
        yield dict(t=t, readyAt=t+.2, candidates=rays)


class BounceTests(unittest.TestCase):
    def test_mono_stereo_and_mirroring(self):
        for sign, side in ((1, 'near'), (-1, 'far')):
            for stereo in (False, True):
                for fps in (30, 50):
                    with self.subTest(sign=sign, stereo=stereo, fps=fps):
                        call, = forecast(sequence(sign, stereo, fps))
                        self.assertEqual(call['evidence'], 'angular_double_bounce')
                        self.assertAlmostEqual(call['firstTurn'], 1.)
                        self.assertAlmostEqual(call['t'], 1.8)
                        self.assertAlmostEqual(call['availableAt'], 1.8+LOOK+.2)
                        self.assertEqual(call['monoTarget'], not stereo)
                        self.assertEqual(call['side'], side)
                        self.assertFalse(call['scoreEligible'])
                        self.assertFalse(call['confirmed'])

    def test_no_eof_flush_and_stable_publication(self):
        data = list(sequence())
        short = [data[0]]+[p for p in data[1:] if p['t'] < 1.8+LOOK]
        self.assertEqual(list(forecast(short)), [])
        prefix = list(forecast(data[:len(short)+1]))
        self.assertEqual(len(prefix), 1)
        for p in data[len(short)+1:]:
            p['candidates'] = []
        self.assertEqual(prefix, list(forecast(data)))

    def test_return_vetoes_double(self):
        data = list(sequence())
        for i, p in enumerate(data[1:]):
            if 2.2 <= p['t'] <= 2.5:
                p['candidates'] = [bearing(-1, 0, p['t'], i, .55-2*(p['t']-2.2))]
        self.assertEqual(list(forecast(data)), [])

    def test_crossing_breaks_chain(self):
        data = list(sequence())
        for i, p in enumerate(data[1:]):
            if 1.24 <= p['t'] <= 1.56:
                p['candidates'] = [bearing(-1, 0, p['t'], i, .48-1.8*(p['t']-1.24))]
        self.assertFalse(any(e['firstTurn'] is not None for e in forecast(data)))

    def test_stationary_and_absent_do_not_bounce(self):
        for disappear in (True, False):
            data = list(sequence())
            for i, p in enumerate(data[1:]):
                if disappear and p['t'] > 1.7:
                    p['candidates'] = []
                if not disappear:
                    p['candidates'] = [bearing(1, 0, p['t'], i, -.12)]
            self.assertEqual(list(forecast(data)), [])

    def test_disjoint_views_do_not_average(self):
        a = bearing(1, 0, 2, 60, -.1)
        for b in (bearing(-1, 1, 2, 60, -.1), dict(a), bearing(1, 1, 2, 60, .3)):
            self.assertIsNone(sample(2., [a, b]))

    def test_off_court_projection_is_rejected(self):
        data = list(sequence())
        for i, p in enumerate(data[1:]):
            if p['candidates']:
                h = p['candidates'][0]['direction'][2]
                p['candidates'] = [bearing(1, 0, p['t'], i, max(-.05, h+.075))]
        self.assertEqual(list(forecast(data)), [])

    def test_incompatible_clock_and_oracle_rejected(self):
        for patch in (dict(readyAt=99.), dict(t=99.), dict(winner='near')):
            data = list(sequence())
            data[3].update(patch)
            with self.assertRaises(ValueError):
                list(forecast(data))
        data = list(sequence())
        data[31]['candidates'][0]['xyz'] = [1., 2., 3.]
        with self.assertRaises(ValueError):
            list(forecast(data))

    def test_header_context_cannot_predict(self):
        data = list(sequence())
        old = list(forecast(data))
        data[0].update(firstServerSide=-1, nearTeam=1, matchId='another')
        self.assertEqual(old, list(forecast(data)))
        with TemporaryDirectory() as d:
            f = Path(d)/'optical.jsonl'
            f.write_text(''.join(json.dumps(r)+'\n' for r in data))
            self.assertEqual(old, list(detect(f)))


if __name__ == '__main__':
    unittest.main()
