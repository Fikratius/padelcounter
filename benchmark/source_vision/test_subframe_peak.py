import unittest
import numpy as np
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter1d, shift
from subframe_peak import refine_peak

class Tests(unittest.TestCase):
    def test_exact_parabolic_peak(self):
        for frac in (-.49,-.25,0,.25,.49):
            x=np.arange(21); score=1-(x-10-frac)**2*.01
            self.assertAlmostEqual(refine_peak(score,10),frac*.02,places=12)
    def test_reject_edge_flat_and_nonmaximum(self):
        for s,k in [([1,0,0],0),([1,1,1],1),([2,1,3],1),([0,float('nan'),0],1)]:
            self.assertIsNone(refine_peak(s,k))
    def test_fractional_motion_delay(self):
        rng=np.random.default_rng(42)
        a=gaussian_filter1d(rng.normal(0,5,(4000,4)),3,axis=0)+10
        for lag in (16.25,16.75,17.4,-12.3):
            b=shift(a,(lag,0),order=3,mode='nearest')
            x=a[1500:2500]; y=b[900:3100]
            curves=[]
            for i in range(4):
                u=x[:,i]-x[:,i].mean();v=y[:,i];w=len(u)
                cs=np.r_[0,np.cumsum(v)];ss=np.r_[0,np.cumsum(v*v)]
                den=np.linalg.norm(u)*np.sqrt(np.maximum(0,ss[w:]-ss[:-w]-(cs[w:]-cs[:-w])**2/w))
                curves.append(np.divide(correlate(v,u,mode='valid',method='fft'),den,out=np.zeros_like(den),where=den>1e-8))
            score=np.mean(curves,axis=0);k=int(np.argmax(score));coarse=(k-600)*.02;delta=refine_peak(score,k)
            self.assertIsNotNone(delta)
            self.assertLess(abs(coarse+delta-lag*.02),abs(coarse-lag*.02))
            self.assertLess(abs(coarse+delta-lag*.02),.001)
            print('lag_ms',lag*20,'coarse_ms',coarse*1000,'refined_ms',(coarse+delta)*1000)

if __name__=='__main__':unittest.main()
