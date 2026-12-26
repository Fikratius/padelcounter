import unittest

import numpy as np

from .activity import CourtActivity
from .replay import projection


class Activity(unittest.TestCase):
    def test_erased_margin_quiet_court_and_delayed_response(self):
        sy,sx = projection()
        y,x = np.indices(sy.shape)
        court = (abs(x-80)<(y*.43+23)) & (y>=19) & (y<78)
        near,far = court & (y>=43),court & (y<43)
        gate = CourtActivity(near,far,sy,sx)
        blank = np.zeros_like(y,dtype=np.int16)
        for i in range(120):
            d = blank.copy()
            d[(sy<=26)&(sx<=56)] = 255
            self.assertFalse(gate.update(d))
        hit, reply = blank.copy(), blank.copy()
        hit[50:54,70:76] = 40
        reply[28:32,76:82] = 40
        self.assertFalse(gate.update(hit))
        self.assertFalse(gate.update(blank))
        self.assertTrue(gate.update(reply))
        gate.reset()
        self.assertFalse(gate.update(hit))
        self.assertFalse(gate.update(blank))

    def test_no_visible_region(self):
        a = np.zeros((120,120),dtype=int)
        with self.assertRaises(ValueError):
            CourtActivity(a==0,a==0,a,a)
