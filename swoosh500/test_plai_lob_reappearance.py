import unittest
from dataclasses import replace
from math import nan

from .plai_finish import _low_reappearance
from .plai_rig_exchange import Bearing


class TestLobReappearance(unittest.TestCase):
    def setUp(self):
        self.last = Bearing(4, 1, 16, 9, 6, 1.7, 1.75)
        self.down = Bearing(5.3, 1, 18, -1.7, 7, 2.2, 0.52)
        self.dip = Bearing(5.4, 1, 19, -4.2, 7, 2.4, 0.18)
        self.up = Bearing(5.5, 1, 20, -2.3, 7, 2.6, 0.45)

    def test_low_turn_after_missing_lob_on_both_halves(self):
        for side in (-1, 1):
            rows = [replace(p, side=side) for p in (self.down, self.dip, self.up)]
            self.assertTrue(_low_reappearance(replace(self.last, side=side), rows))

    def test_no_veto_from_roll_glint_or_unrelated_rays(self):
        for up in (
            replace(self.up, pitch=-4),
            replace(self.up, height=0.21),
            replace(self.up, height=nan),
            replace(self.up, side=-1),
            replace(self.up, az=-40),
            replace(self.up, t=5.95),
        ):
            with self.subTest(up=up):
                self.assertFalse(
                    _low_reappearance(self.last, [self.down, self.dip, up])
                )

    def test_no_veto_beyond_existing_capture_deadline(self):
        before = [replace(self.down, t=5.8), replace(self.dip, t=5.9)]
        self.assertTrue(_low_reappearance(self.last, before + [replace(self.up, t=6)]))
        self.assertFalse(
            _low_reappearance(self.last, before + [replace(self.up, t=6.01)])
        )
