import unittest,numpy as np
from image_impulse_audit import compare
class TestImpulse(unittest.TestCase):
    def test_smooth_and_kink(self):
        t=np.linspace(-.2,.2,21)
        uv=np.column_stack([100+50*t+3*t*t,120-25*t])
        self.assertEqual(compare(t,uv,0)['status'],'no_supported_kink')
        uv[:,0]+=300*np.maximum(t,0)
        self.assertEqual(compare(t,uv,0)['status'],'conditional_kink')
    def test_missing(self):
        self.assertEqual(compare([0,.02],[[1,2],[3,4]],0)['status'],'insufficient_two_sided_samples')
if __name__=='__main__':unittest.main()
