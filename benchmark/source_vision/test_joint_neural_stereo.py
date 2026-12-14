import unittest
from joint_neural_stereo import bank,cue,annotate,assemble_neural

def hyp(neural,shift):
    rows=[]
    for i in range(8):
        p=dict(xyz=[4+shift,5+i*.1,1],monoIndexA=shift,monoIndexB=shift,gopro_frame=100+i,neuralCue=neural)
        rows.append(dict(frame=i,t=i*.02,source=p))
    return dict(observations=rows,start=0,end=.14,score=7.,reprojectionMean=1.,coef=[4+shift,5,1,0,5,0],center=0)
class TestJoint(unittest.TestCase):
    def test_bank_indices(self):
        r=dict(frame=0,t=0,ball=[[i,0,1] for i in range(24)],scores=[i/24 for i in range(24)])
        b=bank(r)
        self.assertEqual(len(b['rawIndices']),16)
        self.assertEqual(b['rawIndices'][0],23)
        self.assertEqual(b['candidates'][0],r['ball'][23])
        self.assertEqual(b['scores'][0],r['scores'][23])
    def test_competing_tracks(self):
        hs=[hyp(-1.5,0),hyp(1.5,1)]
        out,amb=assemble_neural(hs,0)
        self.assertEqual(len(out),0)
        self.assertEqual(amb,1)
        out,amb=assemble_neural(hs,1)
        self.assertEqual(len(out),1)
        self.assertEqual(out[0]['observations'][0]['source']['monoIndexA'],1)
        self.assertEqual(amb,0)
    def test_bounded_cue(self):
        self.assertEqual(cue(1),2)
        self.assertEqual(cue(0),-2)
        self.assertEqual(cue(.5),0)
if __name__=='__main__':unittest.main()
