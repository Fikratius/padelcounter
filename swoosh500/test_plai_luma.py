import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('av') and importlib.util.find_spec('cv2'),
                     'Video dependencies required')
class Luma(unittest.TestCase):
    def setUp(self):
        self.meta = dict(count=9, fps=30, mount=1, width=640, height=400)
        self.data = np.zeros((9,4,3))
        self.record = dict(id='pixels', fps=30, mount=1, scoreEligible=False,
                           supportFilter='past-normalised-v1', frames=self.data.tolist())

    def test_past_only_no_replacement(self):
        from .plai_luma import supplement
        self.record['frames'][1][1] = [.57, .3, .98]
        self.data[:4,1] = [[.4,.6,.5],[.4,.35,.97],[.41,.35,.46],[.9,.4,.35]]
        r = supplement(self.record, self.meta, self.data)
        self.assertEqual(r['lumaAdditions'], 1)
        self.assertEqual(r['frames'][1][1], self.record['frames'][1][1])
        self.assertEqual(r['frames'][2][1], [.41,.35,.46])
        self.assertEqual(r['frames'][0][1][-1], 0)
        self.assertEqual(r['frames'][3][1][-1], 0)

    def test_bad_sensor(self):
        from .plai_luma import supplement
        with self.assertRaises(ValueError):
            supplement(self.record, dict(self.meta, count=8), self.data)
        for row in [[.4,.4,np.nan], [-.1,.3,.8], [.4,.2,1.1]]:
            self.data[0,0] = row
            with self.assertRaises(ValueError):
                supplement(self.record, self.meta, self.data)

    def test_temporal_patch(self):
        from .plai_luma import candidates
        blank = np.zeros((42, 42), np.uint8)
        frame = blank.copy()
        frame[14:17, 28:31] = 214
        self.assertEqual(list(candidates(frame, [blank])), [])
        (x,y,ft), = list(candidates(frame, [blank,blank]))
        self.assertEqual((x,y,len(ft)), (29,15,218))
        self.assertFalse(list(candidates(frame, [frame,frame])))
