import unittest,numpy as np
from player_motion_clock import anchor
class Tests(unittest.TestCase):
 def test_offset(self):
    from scipy.ndimage import gaussian_filter1d
    rng=np.random.default_rng(42);t=np.arange(0,80,.02)
    a=gaussian_filter1d(rng.normal(0,5,(len(t),4)),3,axis=0)+10
    x=dict(t=40,times=t.tolist(),motion=a.tolist())
    y=dict(t=40,times=t.tolist(),motion=np.roll(a,17,axis=0).tolist())
    q=anchor(x,y);self.assertTrue(q['accepted'],q);self.assertAlmostEqual(q['offset'],.34,places=2)
 def test_blank(self):
    t=np.arange(0,80,.02);x=dict(t=40,times=t.tolist(),motion=np.zeros((len(t),4)).tolist())
    self.assertFalse(anchor(x,x)['accepted'])
if __name__=='__main__':unittest.main()
