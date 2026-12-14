import unittest,numpy as np
from long_image_paths import build,edge,metrics
from mono_tracks import generate,poly_fit
def fragment(i,start,end,*,shift=0,index=0):
    obs=[dict(frame=f,t=f/50,index=index,uv=[200+180*f/50+shift,300+40*f/50]) for f in range(start,end+1)]
    center=np.mean([q['t'] for q in obs])
    coef=poly_fit(np.array([q['t'] for q in obs]),np.array([q['uv'] for q in obs]),center)
    return dict(id=str(i),start=obs[0]['t'],end=obs[-1]['t'],observations=obs,center=float(center),coef=coef.tolist(),score=.9)
class Tests(unittest.TestCase):
 def test_long_overlap(self):
    tr=[fragment(i,k,k+14) for i,k in enumerate(range(0,141,10))]
    out=build(tr);p=out['paths'][0];self.assertGreater(p['metrics']['span'],3);self.assertEqual(p['metrics']['longestObservedRun'],155);self.assertFalse(p['identityCertified'])
 def test_gap_not_observed(self):
    tr=[fragment(0,0,14),fragment(1,19,33)]
    self.assertLess(build(tr)['paths'][0]['metrics']['span'],.3)
    p=build(tr,allow_gap=True)['paths'][0];self.assertEqual(p['metrics']['missingFrames'],4);self.assertEqual(p['metrics']['modelLinks'],1);self.assertEqual(p['metrics']['longestObservedRun'],15);self.assertEqual(len(p['observations']),30)
 def test_conflict(self):
    a=fragment(0,0,14);b=fragment(1,10,24,index=1);self.assertIsNone(edge(a,b,True))
    c=fragment(2,19,33,shift=100);self.assertIsNone(edge(a,c,True))
 def test_raw_measured(self):
    rng=np.random.default_rng(42);rows=[]
    for i in range(101):
        t=i/50;p=[200+180*t,300+40*t,6];clutter=[[float(x),float(y),4] for x,y in rng.uniform([0,0],[900,700],(8,2))]
        rows.append(dict(frame=i,t=t,candidates=[p]+clutter))
    tr=generate(rows,budget=8);p=build(tr)['paths'][0]
    self.assertGreater(p['metrics']['span'],1.5)
    self.assertTrue(all(o['uv']==rows[o['frame']]['candidates'][o['index']][:2] for o in p['observations']))
    self.assertTrue(all(o['index']==0 for o in p['observations']))
if __name__=='__main__':unittest.main()
