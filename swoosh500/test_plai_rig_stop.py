import unittest
from unittest.mock import patch

from .plai_rig_stop import advance


class StopTests(unittest.TestCase):
    def setUp(self):
        self.group = dict(start=1., end=6., availableAt=8.5, halves=4, half=1,
                          height=.3, tailTicks=7, swing=.55, raysTicks=85,
                          lowest=-.01, toward=3, serve=False, evidence='lost_high')
        self.peak = dict(t=6.4, availableAt=10.6)
        self.base = dict(start=1., t=6., availableAt=8.5, side='near', evidence='lost_flight')

    def test_stop_alone_never_selects_side(self):
        self.assertFalse(list(advance([self.group], [self.base], [], [], [])))
        [e] = advance([self.group], [self.base], [], [dict(self.peak, side='far')], [])
        self.assertEqual(e['side'], 'near')
        self.assertEqual(e['availableAt'], 10.6)
        self.assertFalse(e['confirmed'] or e['scoreEligible'])

    def test_respect_geometry_availability_and_cooldown(self):
        g = dict(self.group, availableAt=12.)
        [e] = advance([g], [self.base], [], [self.peak], [])
        self.assertEqual(e['availableAt'], 12.)
        self.assertFalse(list(advance([g], [self.base], [], [dict(t=12., availableAt=16.2)], [])))
        prior = dict(self.group, start=0., end=4., availableAt=6.5, serve=True)
        self.assertFalse(list(advance([prior, self.group], [self.base], [], [self.peak], [])))

    def test_must_wait_if_detector_could_emit_another_peak(self):
        with patch('swoosh500.plai_rig_stop.DEAD', 30):
            with self.assertRaises(ValueError):
                list(advance([self.group], [self.base], [], [self.peak], []))
