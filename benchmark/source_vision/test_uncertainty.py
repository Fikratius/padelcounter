import unittest,numpy as np
from uncertainty import estimate
from mono_stereo import projection,trajectory
from stereo import ROOT,load
CAL=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
class Tests(unittest.TestCase):
    def test_covariance(self):
        p=np.array([5.,10.,1.])
        a,b=[projection(c,[p])[0] for c in CAL]
        r=estimate(a,b,CAL,0,0)
        C=np.asarray(r['covariance'])
        self.assertTrue(np.allclose(C,C.T))
        self.assertTrue(np.min(np.linalg.eigvalsh(C))>=-1e-10)
        self.assertGreater(r['maxSigma'],.05)
        self.assertFalse(r['clockUncertaintyIncluded'])
        self.assertFalse(r['certified'])
    def test_assumed_noise_scale(self):
        p=np.array([5.,10.,1.]);a,b=[projection(c,[p])[0] for c in CAL]
        r=estimate(a,b,CAL,0,0);s=estimate(a,b,CAL,0,0,sigma_a=1.,sigma_b=1.)
        self.assertAlmostEqual(s['maxSigma'],2*r['maxSigma'])
    def test_clock(self):
        q=np.array([4.,8.,1.,3.,24.,2.])
        a=projection(CAL[0],[trajectory(q,.05,0)])[0]
        b=projection(CAL[1],[trajectory(q,.058,0)])[0]
        r=estimate(a,b,CAL,.05,.058,coef=q,center=0)
        self.assertTrue(r['clockUncertaintyIncluded'])
        self.assertEqual(r['assumedClockSigma'],.002)
        self.assertFalse(r['certified'])
if __name__=='__main__':unittest.main()
