import unittest,numpy as np
from continuous_track import solve,surface_contacts
def candidate(p,i):
    return dict(xyz=list(map(float,p)),sep=.015,clockResidual=.001,angle=.08,frame=i,gopro_frame=i,a=[1,2],b=[3,4])
def flight(ambiguous=False):
    rng=np.random.default_rng(42);rows=[]
    for i in range(55):
        t=i/50;p=np.array([3+4*t,4+6*t,2+2*t-4.905*t*t])
        p+=rng.normal(0,.015,3)
        cs=[] if 22<=i<=25 else [candidate(p,i)]
        if ambiguous and cs:cs.append(candidate(p+np.array([2,0,0]),i))
        rows.append(dict(t=t,frame=i,candidates=cs))
    return rows
def event(kind):
    rows=[]
    for i in range(20):
        t=(i-9.5)*.02
        if kind=='floor':p=[5+3*t,8,.035+(-4 if t<0 else 3)*t-4.905*t*t]
        elif kind=='net':p=[5,10+(8 if t<0 else -2)*t,.65-1*t-4.905*t*t]
        else:p=[5,10+8*t,.65-1*t-4.905*t*t]
        rows.append(dict(frame=i,t=t+.2,source=candidate(p,i),trackId='t1'))
    return {'id':'t1','observations':rows}
class Tests(unittest.TestCase):
    def test_gap_and_provenance(self):
        f=flight();r=solve(f,tol=.18,min_support=5)
        rows=[q for t in r['tracklets'] for q in t['observations']]
        self.assertGreater(len(rows),25)
        self.assertTrue(all(q['source'] in f[q['frame']]['candidates'] for q in rows))
        self.assertTrue(all(q['frame'] not in range(22,26) for q in rows))
        self.assertTrue(any(t['start']<.42 and t['end']>.52 for t in r['tracklets']))
        self.assertTrue(all(not q['identityCertified'] for q in rows))
    def test_ambiguity(self):
        r=solve(flight(True),tol=.18,min_support=5)
        self.assertLessEqual(sum(len(x['observations']) for x in r['tracklets']),8)
    def test_contacts(self):
        self.assertTrue(any(e['kind']=='floor' for e in surface_contacts([event('floor')])))
        self.assertTrue(any(e['kind']=='net' for e in surface_contacts([event('net')])))
        self.assertFalse(surface_contacts([event('flythrough')]))
        x=event('net');a={**x,'observations':x['observations'][:10]};b={**x,'id':'t2','observations':x['observations'][10:]}
        self.assertFalse(surface_contacts([a,b]))
        self.assertTrue(all(not e['confirmed'] for e in surface_contacts([event('net')])))
if __name__=='__main__':unittest.main()
