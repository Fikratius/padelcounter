import unittest
from swoosh500.scoreboard_ledger import build
class Test(unittest.TestCase):
    def rows(self,points):return [dict(t=i,confidence=95,state=((0,0),(p,'0'))) for i,p in enumerate(points)]
    def test_noise(self):
        r=build(self.rows(['0']*3+['40']+['15']*3));self.assertEqual(len(r['events']),1);self.assertEqual(r['events'][0]['t'],4)
    def test_gap(self):
        r=build(self.rows(['0']*3+['30']*3+['40']*3));self.assertEqual(len(r['events']),0);self.assertEqual(len(r['review']),2)
    def test_low_confidence(self):
        rows=self.rows(['0']*3+['15']*3);rows[4]['confidence']=10;self.assertFalse(build(rows)['events'])
