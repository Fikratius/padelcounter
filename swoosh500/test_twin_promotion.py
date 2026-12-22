import unittest
from swoosh500.twin_promotion import evaluate

class Promotion(unittest.TestCase):
    def rows(self):
        return [dict(match_id=k,split='test',independentReference=True,fullMatch=True,reference_sha256='r'+k,video_sha256='v'+k,rig_sha256='g',referencePoints=10,missed=2,extra=0,wrongWinner=0) for k in ('a','b')]
    def test_improvement(self):
        a,b=self.rows(),self.rows();b[0]['missed']=1
        self.assertTrue(evaluate(a,b)['eligible'])
        b[1]['missed']=3;self.assertFalse(evaluate(a,b)['eligible'])
    def test_leakage(self):
        a,b=self.rows(),self.rows();b[0]['split']='train'
        with self.assertRaises(ValueError):evaluate(a,b)
    def test_reference_change(self):
        a,b=self.rows(),self.rows();b[0]['reference_sha256']='changed'
        with self.assertRaises(ValueError):evaluate(a,b)

if __name__=='__main__':unittest.main()
