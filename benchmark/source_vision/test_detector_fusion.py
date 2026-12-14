import unittest
from detector_fusion import fuse,prepare
def frame():return dict(frame=2,t=.04,candidates=[[100,100,12],[200,200,7],[102,103,10],[300,300,4]])
def neural(d=None):return dict(frame=2,t=.04,detections=[] if d is None else d)
def box(x,y,confidence=.8):return dict(x=x,y=y,w=8,h=8,confidence=confidence)
class Tests(unittest.TestCase):
    def test_abstention_preserves_classical(self):
        self.assertEqual(fuse(frame(),neural(),3)['candidates'],frame()['candidates'][:3])
    def test_promote_supported_measurements(self):
        r=fuse(frame(),neural([box(200,200)]),3)
        self.assertEqual(r['candidates'][0],frame()['candidates'][1])
        self.assertEqual(r['candidateProvenance'][0]['classicIndex'],1)
        self.assertEqual(len(r['candidates']),3)
    def test_new_neural_center_no_interpolation(self):
        r=fuse(frame(),neural([box(50,60)]),2)
        self.assertEqual(r['candidates'],[[50,60,64],[100,100,12]])
        self.assertEqual(r['candidateProvenance'][0]['kind'],'neural_box')
    def test_clock_and_low_confidence(self):
        self.assertRaises(ValueError,fuse,frame(),dict(neural(),frame=3))
        self.assertEqual(fuse(frame(),neural([box(50,60,.2)]),3)['candidates'],frame()['candidates'][:3])
    def test_neural_only_and_classical_only(self):
        n=neural([box(200,200)])
        self.assertEqual(fuse(frame(),n,24,'neural')['candidates'],[[200,200,64]])
        self.assertEqual(fuse(frame(),n,24,'classical')['candidates'],frame()['candidates'])
    def test_motion_priority_retains_reserve(self):
        n=neural([dict(box(50,60,.95),persistentStationary=True),dict(box(200,200,.5),persistentStationary=False)])
        r=fuse(frame(),n,24,'neural_motion')
        self.assertEqual(r['candidates'],[[200,200,64],[50,60,64]])
    def test_alignment(self):
        d=dict(camera='a',fps=50,calibration_size=[1500,810],segments=[dict(id=1,frames=[frame()])])
        p=dict(d,segments=[dict(id=1,frames=[neural()])])
        self.assertEqual(len(prepare(d,p,'hybrid')['segments']),1)
        self.assertRaises(ValueError,prepare,d,dict(p,camera='b'),'hybrid')
if __name__=='__main__':unittest.main()
