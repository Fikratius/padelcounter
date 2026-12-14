import unittest
from neural_beam import track,filter_candidates
def seq(gap=range(16,21),rival=False):
    rows=[]
    for i in range(50):
        t=i/50;ds=[dict(x=300.,y=300.,w=8.,h=8.,confidence=.99)]
        if i not in gap:ds.append(dict(x=100+5*i,y=120+2*i+.01*i*i,w=8.,h=8.,confidence=.8))
        if rival:ds.append(dict(x=180+5*i,y=120+2*i+.01*i*i,w=8.,h=8.,confidence=.8))
        rows.append(dict(frame=i,t=t,detections=ds))
    return rows
class Tests(unittest.TestCase):
    def test_gap(self):
        f=seq();r=track(f);obs=r['observed']
        self.assertGreater(len(obs),25)
        self.assertTrue(all(any(p['x']==d['x'] and p['y']==d['y'] for d in f[p['frame']]['detections']) for p in obs))
        self.assertTrue(all(p['frame'] not in range(16,21) for p in obs))
        self.assertTrue(any(x['live'] and x['live']['predicted'] for x in r['timeline'][16:21]))
        self.assertTrue(all(not p['identityCertified'] for p in obs))
        self.assertTrue(all(not x['candidates'] for x in filter_candidates(f,r,'selected')[16:21]))
    def test_causal(self):
        a,b=track(seq()[:30]),track(seq())
        self.assertEqual(a['timeline'],b['timeline'][:30])
        self.assertEqual(a['observed'],[p for p in b['observed'] if p['readyAt']<=29/50])
    def test_rival(self):
        r=track(seq(gap=[],rival=True))
        self.assertLess(len(r['observed']),15)
if __name__=='__main__':unittest.main()
