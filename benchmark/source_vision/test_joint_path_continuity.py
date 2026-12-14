import unittest
from joint_path_continuity import filter_path
from joint_neural_lag_ab import inverse
class TestContinuity(unittest.TestCase):
    def test_fragment_rejection(self):
        points=[dict(frame=i,xyz=[4,5+.1*i,1],neuralCue=1.) for i in range(8)]
        points += [dict(frame=i,xyz=[9,15+.01*i,1],neuralCue=-1.) for i in range(8,14)]
        keep,c=filter_path(points)
        self.assertEqual(len(keep),8)
        self.assertEqual(c['incompatibleJump'],1)
        self.assertEqual(c['lowEvidenceFragment'],6)
    def test_capture_clock(self):
        c=dict(center=2000.,offset=.17,drift=.00008)
        t=350.
        self.assertAlmostEqual(inverse(t+c['offset']+c['drift']*(t-c['center']),c),t)
    def test_missing_cue(self):
        pts=[dict(frame=i,xyz=[4,5+.1*i,1]) for i in range(8)]
        self.assertEqual(filter_path(pts)[0],[])
if __name__=='__main__':unittest.main()
