"""Geometric contact tests. No archived images or match labels."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from .plai_rig_contact import contact, detect
from .plai_rig_judge import Dot


def sample(t, side, depth, z, speed=None, vz=0):
    direction = [side*depth, 0., z-.76]
    unit = tuple(x/math.hypot(*direction) for x in direction)
    fit = dict(xyz=(5., 10+side*depth, z),
               velocity=(0., side*speed, vz) if speed is not None else None,
               travelSign=side if speed and speed > 0 else -side if speed else None)
    return Dot(t, side, unit, True, fit)


def crossing(side, lateral=False, height=2.6):
    """An analytic flight, travelling through a blind spot at the net."""
    k = .22
    rows, rays = [], {}
    for i in [6, 7, 8, 9, *range(20, 28), *range(34, 44)]:
        t, dt = i/30, (i-30)/30
        q = -math.expm1(-k*dt)/k
        if i < 10:
            x, y, z = 1., -5., .045+.03*abs(i-7)
        else:
            x, y = (2.+5.8*q, 12.*q) if lateral else (.6, 15.*q)
            z = height+1.2*q-9.81*(dt-q)/k
        s = side if y > 0 else -side
        rays[t] = []
        for lens in (0, 1):
            origin = (s*.05, .06 if lens else -.06, .76)
            vector = (side*y-origin[0], x-origin[1], z-origin[2])
            direction = tuple(a/math.hypot(*vector) for a in vector)
            rays[t].append(dict(direction=direction, origin=origin,
                                side=s, camera=f'{s}:{lens}', observationId=f'{i}-{lens}',
                                angularSigma=.002, provenance='input_ray', readyAt=t+.1))
        rows.append(Dot(t, s, direction, True, None))
    return rows, rays


def blocked(side=1, z=.55):
    rows = [sample(.1, -side, 1., 1.2), sample(.3, side, 2., .85, 9.),
            sample(.6, side, 4., .09), sample(.7, side, 4.7, .4)]
    for i in range(7):
        dt = (8-i)/30
        rows.append(sample(1.3-dt, side, 10*dt, z-4.905*dt*dt, -10., 9.81*dt))
    return rows


class ContactTest(unittest.TestCase):
    def test_crossing_and_mirror(self):
        for side, winner in ((1, 'far'), (-1, 'near')):
            for lateral, evidence in ((False, 'glass_before_floor'), (True, 'side_before_floor')):
                rows, rays = crossing(side, lateral)
                hit = contact(rows, 4, rays)
                self.assertEqual((hit['evidence'], hit['side']), (evidence, winner))
                self.assertGreater(hit['heightM'], .18)
                self.assertFalse(hit['scoreEligible'] or hit['confirmed'])
                self.assertLess(hit['t'], hit['availableAt'])

    def test_floor_first_missing_rays_and_serve(self):
        rows, rays = crossing(1, height=1.4)
        self.assertIsNone(contact(rows, 4, rays))
        rows, rays = crossing(1)
        self.assertIsNone(contact(rows, 4))
        self.assertIsNone(contact(rows[4:], 4, rays))
        rays.pop(rows[-3].t)
        self.assertIsNone(contact(rows, 4, rays))

    def test_volley_requires_earlier_exchange(self):
        rows, rays = crossing(1)
        volley = rows[4:]
        self.assertIsNone(contact(volley, 4., rays))
        prior = [sample(i/20, 1, 4., .06+.1*abs(i-4)) for i in range(8)]
        review = contact(prior+volley, 4., rays)
        self.assertEqual(review['confidence'], 'review')
        self.assertEqual(review['evidence'], 'glass_before_floor')

    def test_net_before_crossing(self):
        for side, winner in ((1, 'near'), (-1, 'far')):
            hit = contact(blocked(side), 4)
            self.assertEqual((hit['evidence'], hit['side']), ('uncleared_net', winner))
            self.assertAlmostEqual(hit['t'], 1.3, delta=.01)
        self.assertIsNone(contact(blocked(z=1.2), 4))
        self.assertIsNone(contact(blocked()[2:], 4))
        self.assertIsNone(contact(blocked()+[sample(1.6, -1, 1.5, 1.)], 4))

    def test_smash_rebound_blocks_net_fault(self):
        rows = blocked()
        # Depth is usable before a statistically significant velocity sign.
        rows.insert(4, Dot(.9, 1, (1., 0., 0.), True,
                           dict(xyz=(5., 18.7, .85), travelSign=None, velocity=(0., -7., 0.))))
        self.assertIsNone(contact(rows, 4))

    def test_netward_dip_is_separate_review(self):
        rows = [sample(.1, 1, 2, 1.2), sample(.3, -1, 1, 1.),
                sample(.6, 1, 2., 1., 9.)]
        rows += [sample(1.2+i/20, 1, 2-i*.2, .08+.18*abs(i), -4, -3 if i < 0 else 3)
                 for i in range(-5, 5)]
        hit = contact(rows, 4.)
        self.assertEqual((hit['evidence'], hit['confidence']), ('failed_return', 'review'))
        self.assertEqual((hit['t'], hit['side']), (1.2, 'near'))
        self.assertIsNone(contact(rows[1:], 4.))
        self.assertIsNone(contact(rows + [sample(1.6, 1, 3., 1.)], 4.))

    def test_clock_and_eof(self):
        rows, rays = crossing(1)
        with self.assertRaises(ValueError):
            contact(rows, 2., rays)
        with self.assertRaises(ValueError):
            contact(rows[::-1], 4., rays)
        header = dict(schema='swoosh-rays-v1', matchId='test', clockId='twin-pixels',
                      fps=30, mountSide=1, firstServerSide=1, nearTeam=0, start=0,
                      format='golden', setsToWin=2)
        packets = [dict(t=i/30, readyAt=i/30+.2, candidates=rays.get(i/30, []))
                   for i in range(130)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'optical.jsonl'
            def run(frames):
                path.write_text('\n'.join(map(json.dumps, [header]+frames)))
                return list(detect(path))
            self.assertEqual(run(packets[:95]), [])
            hit, = run(packets)
            self.assertEqual(hit['evidence'], 'glass_before_floor')
            with self.assertRaises(ValueError):
                run([dict(packets[0], winner='near')])
