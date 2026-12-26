import unittest

import numpy as np

from .__main__ import classify


class Context(unittest.TestCase):
    def test_scene_boundaries_and_abstention(self):
        frames = np.zeros((300,90,160,3),dtype=np.uint8)
        windows = [(30,110,0),(120,200,0),(1201,1300,1200)]
        model = dict(keys=[],trees=[.7])
        points = classify(windows,30,frames,[1200],model)
        self.assertEqual([p['side'] for p in points],['near','near',None])
        self.assertEqual(points[-1]['reason'],'insufficient_context')
        self.assertEqual(points[0]['t'],3.6667)
        model['trees'] = [.51]
        self.assertEqual(classify(windows,30,frames,[1200],model)[0]['reason'],'weak_vote')
