import unittest
import numpy as np
from global_rally_graph import global_beam
from global_mono_gap import fit,G
class Global(unittest.TestCase):
    def test_motion_and_missing(self):
        rows=[]
        for i in range(50):
            t=i/50
            p=dict(frame=i,gopro_frame=i,rawIndices=[0,0],xyz=[3+2*t,5+3*t,1+2*t-4.905*t*t],sep=.01,neuralCue=1.5,playerDistance=3.)
            q=dict(p,rawIndices=[1,1],xyz=[8,17,.1],neuralCue=-2.)
            rows.append((t,[] if 18<=i<=23 else [p,q]))
        hs,counts=global_beam(rows,32,.7)
        path=hs[0]['path']
        self.assertGreater(len(path),30)
        self.assertTrue(all(p['rawIndices']==[0,0] for p in path))
        self.assertTrue(all(not 18<=p['frame']<=23 for p in path))
        self.assertTrue(all(a['frame']<b['frame'] for a,b in zip(path,path[1:])))
    def test_gravity_and_floor(self):
        ts=np.r_[np.linspace(0,.1,5),np.linspace(.3,.4,5)]
        d=ts-.2
        x=np.c_[3+2*d,4+4*d,.0325+np.where(d<0,-3*d,2*d)-4.905*d*d]
        q=fit(ts,x,.1,.2,('floor',2,.0325,1))
        self.assertIsNotNone(q);self.assertLess(q[1],1e-8)
        self.assertIsNone(fit(ts,x,.1,.2,('net_near',1,9.9675,-1)))
        self.assertAlmostEqual(q[0](.2)[2],.0325)
if __name__=='__main__':unittest.main()
