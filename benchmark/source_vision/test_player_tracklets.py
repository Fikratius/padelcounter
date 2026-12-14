import unittest
from player_tracklets import PlayerTracklets

class TrackletTests(unittest.TestCase):
    def p(self,x,y,i):return dict(xy=[x,y],appearance=[float(j==i) for j in range(4)],side=-1 if y<10 else 1)
    def test_links_gap_expiry(self):
        t=PlayerTracklets(); a=self.p(2,3,0); b=self.p(7,3,1)
        q=t.step(0,[a,b]); ids=[p['trackletId'] for p in q]
        q=t.step(.2,[self.p(7.1,3,1),self.p(2.1,3,0)]);self.assertEqual([p['trackletId'] for p in q],ids[::-1])
        t.step(.4,[b]); q=t.step(.6,[a,b]);self.assertEqual(q[0]['trackletId'],ids[0]);self.assertEqual(t.report()['recovered'],1)
        self.assertEqual(t.step(.8,[]),[]);q=t.step(3,[a]);self.assertNotEqual(q[0]['trackletId'],ids[0]);self.assertFalse(q[0]['identityCertified'])
        with self.assertRaises(ValueError):t.step(3,[a])
    def test_ambiguity(self):
        t=PlayerTracklets();a=self.p(2,3,0);t.step(0,[a]);q=t.step(.2,[a,a]);self.assertTrue(all(p['trackletId'] is None for p in q))
if __name__=='__main__':unittest.main()
