import unittest
from terminal_candidate_refusion import bank,grade
class CandidateTest(unittest.TestCase):
    def test_reserve(self):
        r=dict(ball=[[i,0,1] for i in range(24)],scores=[i/24 for i in range(24)])
        b=bank(r)
        self.assertEqual(len(b),16)
        self.assertIn([0,0,1],b)
        self.assertIn([23,0,1],b)
        self.assertNotIn([7,0,1],b)
    def test_missing_and_outside(self):
        rows=[dict(frame=1,candidates=[[100,100,1]]),dict(frame=2,candidates=[]),dict(frame=3,candidates=[[500,500,1]])]
        self.assertEqual(grade([[1,100,100],[2,100,100],[3,100,100],[4,100,100]],rows,'candidates'),dict(correct=1,missing=1,wrong=1,outside=1))
if __name__=='__main__':unittest.main()
