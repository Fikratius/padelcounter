import unittest
import numpy as np
from side_impact_order_audit import path,fit
from surface_pixel_audit import project
from stereo import ROOT,load
class SideImpact(unittest.TestCase):
    def test_synthetic_wall(self):
        cal=load(ROOT/'calibration.json')
        q=[.15,.0325,2.4,1.9,-2,4,0,1.4,3,0]
        ts=[np.arange(0,.32,.02),np.arange(.003,.32,.017)]
        data=[(t,project(c,path(t,q,'wall_g'))) for t,c in zip(ts,cal)]
        wall=fit(data,cal,'wall_g',[.33,1.8,1.8,-2,4,0],.15)
        smooth=fit(data,cal,'smooth_g',[.33,1.8,1.8,-2,4,0],.15)
        self.assertLess(wall['testRms'],1e-4)
        self.assertLess(wall['testRms'],smooth['testRms'])
        self.assertFalse(wall['confirmed'])
    def test_continuity(self):
        q=[.15,.0325,2.4,1.9,-2,4,0,1.4,3,0,0,0,-9.81]
        a=path([.15-1e-8,.15,.15+1e-8],q,'wall_a')
        self.assertLess(np.max(np.abs(a-a[1])),1e-6)
if __name__=='__main__':unittest.main()
