import unittest, numpy as np
from flight_fit import fit

def frames(ambiguous=False):
    rng=np.random.default_rng(42);out=[]
    for i in range(40):
        t=i/50
        p=np.array([3+5*t,5+7*t,2+2*t-4.905*t*t])
        p+=rng.normal(0,.035,3)
        cs=[] if 18<=i<=20 else [dict(xyz=p.tolist(),sep=.025)]
        if ambiguous and cs:cs.append(dict(xyz=(p+np.array([2,0,0])).tolist(),sep=.025))
        out.append(dict(t=t,frame=i,candidates=cs))
    return out

class FlightTests(unittest.TestCase):
    def test_no_fabrication(self):
        f=frames();r=fit(f)
        self.assertGreater(len(r),20)
        self.assertTrue(all(q['source'] in f[q['frame']]['candidates'] for q in r))
        self.assertTrue(all(q['frame'] not in (18,19,20) and not q['confirmed'] for q in r))
    def test_ambiguity(self):
        self.assertLessEqual(len(fit(frames(True))),2)
if __name__=='__main__':unittest.main()
