import unittest
import numpy as np
from stereo import ROOT,load
from surface_pixel_audit import project
from recalibrated_track_refusion import arrays,pairs,local_support
from court_line_refinement import strip_centers
class TestRefusion(unittest.TestCase):
    def setUp(self):
        self.cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
    def data(self):
        t=np.arange(20)*.02;xyz=np.c_[4+2*t,5+8*t,1+2*t-4.905*t*t]
        uv=[project(c,xyz) for c in self.cal]
        return [[dict(frame=i,t=float(s),trackId=10+k,ball=[list(p)+[1]]) for i,(s,p) in enumerate(zip(t,u))] for k,u in enumerate(uv)],xyz
    def test_exact_flight(self):
        rs,xyz=self.data();a,b=[arrays(r,c) for r,c in zip(rs,self.cal)]
        p=pairs(a,b,self.cal,dict(offset=0,drift=0,center=0))
        keep,err,support=local_support(p,a[0])
        self.assertTrue(np.all(keep));self.assertLess(float(np.max(abs(p['xyz']-xyz))),1e-4)
    def test_track_changes_and_missing_are_not_bridged(self):
        rs,_=self.data()
        for i,r in enumerate(rs[1]):
            r['trackId']=i
        rs[0][7]['ball']=[]
        a,b=[arrays(r,c) for r,c in zip(rs,self.cal)]
        p=pairs(a,b,self.cal,dict(offset=0,drift=0,center=0))
        keep,_,_=local_support(p,a[0]);self.assertFalse(np.any(keep));self.assertFalse(p['ok'][7])
    def test_white_line(self):
        im=np.zeros((100,200,3),np.uint8);im[:]=(120,30,20);im[48:53]=(240,240,240)
        q=strip_centers(im,(10,49,185,49));self.assertGreater(len(q),20)
        self.assertLess(float(np.max(abs(q[:,1]-50))),.3)
if __name__=='__main__':unittest.main()
