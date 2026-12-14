import unittest,numpy as np,cv2 as cv
from mono_tracks import generate
from mono_stereo import joint_fit,projection,trajectory,assemble
from stereo import ROOT,load
CAL=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
Q=np.array([4.,5.,1.4,2.,12.,2.])
def camera(c,fps,offset=0):
    rng=np.random.default_rng(42+c)
    ts=np.arange(0,.37,1/fps)+offset
    uv=projection(CAL[c],trajectory(Q,ts-offset,0))
    rows=[]
    for i,(t,p) in enumerate(zip(ts,uv)):
        candidates=[[float(p[0]),float(p[1]),4]] if i not in (7,8) else []
        candidates.extend([[float(x),float(y),3] for x,y in rng.uniform([500,300],[1000,700],(8,2))])
        rows.append(dict(frame=i,t=float(t),candidates=candidates))
    return rows
class Tests(unittest.TestCase):
    def test_independent_and_gap(self):
        a=camera(0,50);ts=generate(a,budget=24)
        self.assertTrue(ts)
        self.assertTrue(any(len(t['observations'])>=9 and all(p['index']==0 for p in t['observations']) for t in ts))
        self.assertTrue(all(p['uv']==a[p['frame']]['candidates'][p['index']][:2] for t in ts for p in t['observations']))
        self.assertTrue(all(not(p['frame'] in (7,8) and p['index']==0) or p['uv']==a[p['frame']]['candidates'][0][:2] for t in ts for p in t['observations']))
    def test_async_joint(self):
        a,b=camera(0,50),camera(1,60000/1001,.02)
        ma=generate(a,budget=24);mb=generate(b,budget=24)
        hs=[joint_fit(x,y,CAL,.02,threshold=3.5) for x in ma for y in mb]
        hs=[h for h in hs if h]
        self.assertTrue(hs)
        tr,amb=assemble(hs,cal=CAL);self.assertTrue(tr)
        obs=[o for t in tr for o in t['observations']]
        self.assertTrue(all(o['source']['a']==a[o['frame']]['candidates'][o['source']['monoIndexA']][:2] for o in obs))
        self.assertTrue(all(not o['confirmed'] for o in obs))
        self.assertTrue(all(o['source']['uncertainty'] and not o['source']['uncertainty']['certified'] for o in obs))
        self.assertTrue(all(o['source']['modelAssistedEstimate'] and not o['source']['modelAssistedEstimate']['confirmed'] for o in obs))
        self.assertLess(min(np.linalg.norm(np.asarray(h['coef'][3:])-np.array([2,12,2-9.81*h['center']])) for h in hs),1.)
if __name__=='__main__':unittest.main()
