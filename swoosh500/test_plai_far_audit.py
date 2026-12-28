import unittest
from .plai_far_audit import continuous, match


class RecoveryAuditTests(unittest.TestCase):
    def test_missing_source_is_a_barrier(self):
        r = continuous([True]*5+[None]+[False]*6+[None]+[True]*6+[False])
        self.assertEqual(r['runsAtLeastSix'],2)
        self.assertEqual(r['longestMissFrames'],6)
        self.assertEqual(r['missingAtLeastSix'],1)
        self.assertEqual(r['finalTickSeen'],0)
        self.assertEqual(r['fullySeen'],0)

    def test_tails(self):
        r = continuous([True]*7+[None]+[False,True]*3)
        self.assertEqual(r['fullySeen'],1)
        self.assertEqual(r['finalTickSeen'],2)

    def test_stereo_needs_two_unique_views(self):
        r = dict(side=1,origin=[0,0,.76],direction=[1,0,0],camera='1:0')
        p = [5.,18.,.76]
        self.assertEqual(match(None,[r]),0)
        self.assertEqual(match(p,[r,r]),1)
        self.assertEqual(match(p,[r,dict(r,camera='1:1')]),2)
        self.assertEqual(match([5.,2.,.76],[r]),0)
        self.assertEqual(match([5.,18.,1.76],[r]),0)
