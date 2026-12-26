"""Synthetic diagnostics, not a measure of PLAI point accuracy."""
import json
import time
import unittest

import numpy as np

from .tracks import segment


def fixture(n=200):
    a = np.full((n,12,3),-8.,dtype=np.float32)
    a[:,0] = [8,900,450]  # highest logit is fixed glare
    return a


class Flights(unittest.TestCase):
    def test_weak_motion_gaps_and_reversal(self):
        a = fixture()
        for i in range(65):
            if i in (9,10,35):
                continue
            a[15+i,1+i%3] = [-1.2,760+9*min(i,64-i),420+i]
        windows,stats = segment(a,[],30)
        self.assertEqual(windows,[(15,79,0)])
        self.assertEqual(stats['supportedFrames'],62)
        self.assertEqual(segment(a,[],30000/1001)[0], windows)
        self.assertFalse(stats['openTail'])
        json.dumps(stats)

    def test_cut_and_incomplete_rest(self):
        a = fixture()
        for i in range(200):
            if 10<=i<80 or 135<=i<171:
                a[i,2] = [2,740+6*(i%90),475]
        windows,stats = segment(a,[45],30)
        self.assertEqual(windows,[(45,79,45)])
        self.assertTrue(stats['openTail'])
        self.assertEqual(stats['truncatedBouts'],2)

    def test_static_and_mask(self):
        a = fixture()
        a[:,1] = [8,960,510]
        a[:,2] = [6,200,110]
        self.assertEqual(segment(a,[],30)[1]['supportedFrames'],0)
        a[0,1,0] = np.nan
        with self.assertRaises(ValueError):
            segment(a,[],30)

    def test_full_duration_speed(self):
        a = np.random.default_rng(10).uniform([0,710,350],[1,1000,710],(83000,12,3))
        start = time.perf_counter()
        _,stats = segment(a,[],30)
        self.assertLess(time.perf_counter()-start,120)
        self.assertLess(stats['supportedFrames'],len(a)//20)
