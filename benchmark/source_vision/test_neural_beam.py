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
    def test_stationary_kept_in_reserve_not_moving_beam(self):
        frames=seq(gap=[])
        result=track(frames,stationary_reserve=True,max_delay=.16)
        accepted=[p for p in result['observed'] if p['frame']>=12]
        self.assertGreater(len(accepted),25)
        self.assertTrue(all(p['index']==1 for p in accepted))
        for raw,row in zip(frames,filter_candidates(frames,result,'reserve')):
            self.assertEqual({(d['x'],d['y']) for d in raw['detections']},
                             {tuple(c[:2]) for c in row['candidates']})
        self.assertEqual(frames,seq(gap=[]))

    def test_late_backfill_never_promoted(self):
        # A low frame rate needs 200 ms to collect five observations.
        fs=seq(gap=[])
        for f in fs:f['t']=f['frame']/20
        opts=dict(stationary_reserve=True,max_delay=.16)
        self.assertTrue(any(p['frame']==0 for p in track(fs)['observed']))
        result=track(fs,**opts)
        self.assertGreater(len(result['observed']),30)
        self.assertTrue(all(.08-1e-8<=p['readyAt']-p['t']<=.16+1e-8 for p in result['observed']))
        self.assertNotIn(0,[p['frame'] for p in result['observed']])
        prefix=track(fs[:25],**opts)
        self.assertEqual(prefix['observed'],[p for p in result['observed'] if p['readyAt']<=fs[24]['t']])
        self.assertRaises(ValueError,track,fs,max_delay=.01)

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
