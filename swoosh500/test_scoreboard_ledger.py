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
    def test_set_transition(self):
        a=((0,0),(5,4),('40','0'));b=((1,0),(0,0),('0','0'))
        r=build([dict(t=i,confidence=95,state=s) for i,s in enumerate([a]*3+[b]*3)])
        self.assertEqual(r['events'][0]['winner_team'],0)
    def test_golden_transition(self):
        a=((0,0),(2,2),('40','40'));b=((0,0),(2,3),('0','0'))
        r=build([dict(t=i,confidence=95,state=s) for i,s in enumerate([a]*3+[b]*3)],golden=True)
        self.assertEqual(r['events'][0]['winner_team'],1)
