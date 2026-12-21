"""Causal recovery uses fresh pixels, correct packet clocks and temporal evidence."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import cv2
import numpy as np
from .reacquire import follow, moving_peak, reacquire


def target(x, y):
    frame = np.full((100, 160), 42, dtype=np.uint8)
    cv2.circle(frame, (x, y), 2, 207, -1)
    return frame


class ReacquireTests(unittest.TestCase):
    def test_upward_reversal_and_no_extrapolation(self):
        path = np.array([[60., 55.], [62., 58.], [64., 61.]])
        np.testing.assert_allclose(follow(target(66, 59),path), [66, 59], atol=.5)
        self.assertIsNone(follow(target(30, 30),path))
        self.assertIsNone(follow(target(65, 65),path[:2]))
        self.assertFalse(moving_peak(target(66, 59),target(66, 59),np.array([66,59])))

    def simulate(self, paired=True, missed=False):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'clock.json').write_text('[[],[],[],[]]')
            meta = dict(height=100,width=160,count=6,fps=50,mount=1)
            (root/'video.json').write_text(json.dumps(meta))
            raw = np.full((6,4,3),[-1.,-1.,0.])
            for i in range(3):
                raw[i,:2 if paired else 1] = [(60+2*i)/160, .5, .99]
            record = dict(id=root.name,frames=raw.tolist(),mount=1,fps=50)
            def decode(*args):
                for i in range(6):
                    yield i, None if i==3 and missed else target(60+2*i,50)
            with patch(reacquire.__module__+'.decode',decode):
                result = reacquire(root, record)
            self.assertEqual(raw.tolist(),record['frames'])
            return np.array(result['frames'])

    def test_lock_requires_a_pair_and_resets_at_packet_loss(self):
        self.assertTrue((self.simulate()[3:,:2,2]>0).all())
        self.assertFalse(self.simulate(paired=False)[3:,:,2].any())
        self.assertFalse(self.simulate(missed=True)[3:,:,2].any())
