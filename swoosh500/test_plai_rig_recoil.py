import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from . import plai_rig_recoil as net
from .plai_rig_bounce import Sample


def scene(half=1, mirror=1):
    def sample(t, s, elevation, bearing):
        return Sample(t, s, elevation, mirror*math.radians(bearing), (str(t),))

    rows = [sample(1+i/30, -half, .08+.05*i, 10-i) for i in range(6)]
    rows += [sample(1.36+i/30, half, .34-.048*i, 15-i) for i in range(6)]
    rows += [sample(2.6+i/30, half, -.25+.01*i, 79-2*i) for i in range(7)]
    g = dict(start=1, end=rows[-1].t, half=half, halves=2, evidence='incomplete',
             impact=None, raysTicks=len(rows), availableAt=5.4)
    return g, rows


class TestRecoil(unittest.TestCase):
    def test_both_ends_and_both_posts(self):
        for half in (-1, 1):
            for mirror in (-1, 1):
                g, rows = scene(half, mirror)
                c = net.recoil(g, rows)
                self.assertEqual(c['side'], 'near' if half == 1 else 'far')
                self.assertEqual(c['recoilTicks'], 7)
                self.assertLess(c['maxNetDistanceM'], 1)
                self.assertFalse(c['confirmed'] or c['scoreEligible'])

    def test_no_service_only_or_phantom_transfer(self):
        g, rows = scene()
        self.assertIsNone(net.recoil(dict(g, halves=1), rows))
        self.assertIsNone(net.recoil(dict(g, evidence='possible_first_fault'), rows))
        self.assertIsNone(net.recoil(g, rows[6:]))
        self.assertIsNone(net.recoil(g, rows[:6]+rows[-7:]))
        self.assertIsNone(net.recoil(g, rows[:6]+[replace(p, t=p.t+.45) for p in rows[6:12]]+rows[-7:]))
        self.assertIsNone(net.recoil(dict(g, impact={'evidence':'glass_before_floor'}), rows))

    def test_low_track_must_recede_on_one_half(self):
        g, rows = scene()
        for change in (lambda p: replace(p, slope=-.01),
                       lambda p: replace(p, azimuth=math.radians(77)),
                       lambda p: replace(p, azimuth=math.radians(145)-p.azimuth)):
            self.assertIsNone(net.recoil(g, rows[:-7]+list(map(change, rows[-7:]))))
        self.assertIsNone(net.recoil(g, rows[:-1]+[replace(rows[-1], side=-1)]))
        self.assertIsNone(net.recoil(g, rows[:-5]+rows[-2:]))

    def test_late_observations_are_excluded(self):
        g, rows = scene()
        with patch.object(net, '_measurements', return_value=[(q, q.t+.03) for q in rows]):
            self.assertEqual(len(list(net.proposals(None, [g]))), 1)
        with patch.object(net, '_measurements', return_value=[(q, 5.5) for q in rows]):
            self.assertEqual(list(net.proposals(None, [g])), [])

    def test_no_double_award_or_retroactive_edits(self):
        c = net.recoil(*scene())
        original = dict(c, t=c['t']+.05, evidence='angular_floor_tail')
        combined, = net.merge([original], [c])
        self.assertEqual(combined['t'], original['t'])
        self.assertEqual(combined['priorEvidence'], 'angular_floor_tail')
        self.assertEqual(net.merge([original], [dict(c, availableAt=6)]), [original])
        self.assertEqual(net.merge([original], [dict(c, side='near' if c['side']=='far' else 'far')]), [original])
        late = dict(original, start=3, t=5, availableAt=8)
        self.assertEqual(net.merge([late], [c]), [c])
