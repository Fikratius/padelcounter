import unittest,numpy as np
from async_rays import triangulate
from mono_stereo import projection,trajectory
from stereo import ROOT,load
CAL=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
class Tests(unittest.TestCase):
    def test_exact_asynchronous_flight(self):
        q=np.array([4.3,8.,1.,3.,24.,2.])
        for dt in (-.008,-.004,.004,.008):
            ta=.05;tb=ta+dt
            truth=trajectory(q,ta,0)
            a=projection(CAL[0],[truth])[0];b=projection(CAL[1],[trajectory(q,tb,0)])[0]
            raw=triangulate(a,b,CAL,ta,tb)
            fixed=triangulate(a,b,CAL,ta,tb,q,0)
            self.assertIsNotNone(raw);self.assertIsNotNone(fixed)
            self.assertLess(np.linalg.norm(np.asarray(fixed['xyz'])-truth),.0001)
            self.assertGreater(np.linalg.norm(np.asarray(raw['xyz'])-truth),.01)
            self.assertFalse(fixed['confirmed'])
    def test_reject_large_gap(self):
        q=np.array([4.,8.,1.,3.,24.,2.])
        self.assertIsNone(triangulate([700,400],[700,500],CAL,0,.03,q,0))
if __name__=='__main__':unittest.main()
