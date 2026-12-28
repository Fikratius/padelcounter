import math
import unittest

from .plai_rig_edge import bound_stop, sweep
from .plai_rig_judge import Dot


class Oblique(unittest.TestCase):
    def track(self, side, azimuth=75, speed=8):
        rows = []
        for i in range(13):
            a = math.radians(azimuth*i/12)
            direction = (side*math.cos(a), math.sin(a), .4-.02*i)
            direction = tuple(x/math.hypot(*direction) for x in direction)
            fit = (dict(xyz=[5., 10+side*(3.2-i*speed/30), 1.6],
                        velocity=[1.,-side*speed,0.], travelSign=-side) if i<6 else None)
            rows.append(Dot(i/30, side, direction, bool(fit), fit))
        return rows

    def setUp(self):
        self.g = dict(start=0, end=.4, halves=4, serve=False, evidence='lost_high',
                      half=1, availableAt=3.)

    def test_mirror_and_provisional(self):
        for side, expected in [(1,'near'),(-1,'far')]:
            e = sweep(dict(self.g,half=side),self.track(side))
            self.assertEqual(e['side'],expected)
            self.assertEqual(e['evidence'],'wide_return')
            self.assertFalse(e['confirmed'] or e['scoreEligible'])

    def test_control(self):
        self.assertIsNone(sweep(self.g,self.track(1,azimuth=40)))
        self.assertIsNone(sweep(self.g,self.track(1,speed=3)))
        self.assertIsNone(sweep(self.g,self.track(1)[:5]+self.track(1)[10:]))
        self.assertIsNone(sweep(dict(self.g,halves=2),self.track(1)))

    def test_earlier_clock_does_not_move_publication(self):
        e = dict(t=12.,start=6.,availableAt=14.6,evidence='low_after_return',side='near',half=1)
        turn = dict(t=9.,availableAt=11.,evidence='angular_floor_tail',side='near',monoTarget=False)
        peak = dict(t=10.,availableAt=14.2)
        def estimate(q=turn, p=peak, samples=()):
            row, = bound_stop([e],[q],[p],samples)
            return row
        r = estimate()
        self.assertEqual((r['t'],r['availableAt'],r['side'],r['lastSeen']),(10.,14.6,'near',12.))
        self.assertEqual(estimate(q=dict(turn,monoTarget=True)),e)
        self.assertEqual(estimate(p=dict(peak,availableAt=15.)),e)
        self.assertEqual(estimate(samples=[(11.,-1)]),e)
