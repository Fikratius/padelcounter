import unittest,numpy as np
from surface_competition_audit import path,fit
from surface_pixel_audit import project
from stereo import ROOT,load
class SurfaceCompetitionTest(unittest.TestCase):
    def test_measured_net_model(self):
        c=load(ROOT/'calibration.json')
        tc=.20;p=[4,9.9675,.55];v=[1,10,0];q=[tc,*p,*v,1,-2,0]
        t=np.linspace(0,.4,21)
        ts=[t,t+.003];d=[(s,project(cam,path(s,q,'net'))) for cam,s in zip(c,ts)]
        net=fit(d,c,'net',tc,p,v);free=fit(d,c,'free',tc,p,v)
        self.assertLess(net['testRms'],1e-4);self.assertLess(net['testRms'],free['testRms']);self.assertFalse(net['confirmed'])
if __name__=='__main__':unittest.main()
