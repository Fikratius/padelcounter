import unittest
import numpy as np
from stereo import ROOT,load
from surface_pixel_audit import project
from court_joint_calibration import batch_triangulation
from court_recalibration_ab import W,held,ambiguous,evaluate
from recalibrated_replay_export import recalc
class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    def test_exact_static_rays(self):
        xyz=np.array([[4,4,.0325],[5,10,.88],[5.3,15,2],[5,17,0]])
        pix=[project(c,xyz) for c in self.cal]
        q=batch_triangulation(self.cal,pix)
        self.assertLess(float(np.max(np.abs(q-xyz))),1e-4)
    def test_disjoint_landmarks(self):
        self.assertEqual(int(held.sum()),7)
        self.assertFalse(np.any(held&ambiguous))
        r=evaluate(self.cal)
        self.assertEqual(len(r['stereo']),7)
    def test_original_pair_provenance(self):
        xyz=np.array([[4,4,1.]])
        a,b=[project(c,xyz)[0].tolist() for c in self.cal]
        p=dict(a=a,b=b,frame=10,gopro_frame=12,clockResidual=0,readyAt=.5,flightCoef=[0]*6,xyz=[0]*3)
        q=recalc(p,self.cal)
        self.assertIsNotNone(q)
        self.assertEqual(q['frame'],10);self.assertEqual(q['gopro_frame'],12)
        self.assertNotIn('flightCoef',q);self.assertFalse(q['calibrationCertified'])
        self.assertLess(np.linalg.norm(np.asarray(q['xyz'])-xyz[0]),1e-4)
if __name__=='__main__':unittest.main()
