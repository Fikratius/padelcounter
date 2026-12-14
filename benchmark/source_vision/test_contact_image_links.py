import unittest,numpy as np
from mono_tracks import poly_fit,generate
from long_image_paths import build
from contact_image_links import contact_edge,physical_candidates
from stereo import ROOT,load
from mono_stereo import projection
CAL=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
def fragment(i,frames,uv,index=0):
    t=np.asarray(frames)/100;uv=np.asarray(uv);c=float(t.mean())
    return dict(id=str(i),start=float(t[0]),end=float(t[-1]),center=c,coef=poly_fit(t,uv,c).tolist(),score=.95,observations=[dict(frame=int(f),t=float(tt),index=index,uv=p.tolist()) for f,tt,p in zip(frames,t,uv)])
def synthetic(kind,missing=0,shift=0):
    t0=.2;ts=np.arange(41)/100;d=ts-t0
    if kind=='floor':p=np.c_[5+2*d,14+4*d,.0325+np.where(d<0,-5,4)*d-4.905*d*d]
    elif kind=='glass':p=np.c_[5+2*d,.0325+np.where(d<0,-8,6)*d,1.3+1*d-4.905*d*d]
    elif kind=='far_glass':p=np.c_[5+2*d,19.9675+np.where(d<0,8,-6)*d,1.3+1*d-4.905*d*d]
    else:p=np.c_[5+np.where(d<0,4,-8)*d,14+np.where(d<0,4,-8)*d,1.3+np.where(d<0,-2,4)*d-4.905*d*d]
    xy=projection(CAL[0],p)
    a=np.arange(3,21-missing);b=np.arange(20+missing,38)
    return fragment('a',a,xy[a]),fragment('b',b,xy[b]+shift)
class Tests(unittest.TestCase):
 def test_floor_glass_and_impulse(self):
    for k in ('floor','glass','racket'):
        a,b=synthetic(k);e=contact_edge(a,b);self.assertIsNotNone(e,k)
        old=build([a,b],allow_gap=True);new=build([a,b],allow_gap=True,allow_contact=True,calibration=CAL[0])
        p=new['paths'][0];self.assertGreater(p['metrics']['span'],old['paths'][0]['metrics']['span']);self.assertEqual(p['metrics']['contactLinks'],1)
        self.assertEqual(p['metrics']['measured'],35);self.assertEqual(p['metrics']['missingFrames'],0);self.assertFalse(p['identityCertified'])
        link=next(q for q in p['links'] if q['kind']=='contact_hypothesis');self.assertFalse(link['confirmed'])
        if k!='racket':self.assertTrue(any(q['surface']==('floor' if k=='floor' else 'back_glass_near') for q in link['surfaceAlternatives']),str(link))
 def test_gap_and_false_join(self):
    a,b=synthetic('floor',missing=2);p=build([a,b],allow_contact=True)['paths'][0]
    self.assertEqual(p['metrics']['missingFrames'],3);self.assertEqual(p['metrics']['contactLinks'],1)
    a,b=synthetic('floor',missing=2,shift=100);self.assertIsNone(contact_edge(a,b))
    a,b=synthetic('floor');b['observations'][0]['index']=1;self.assertIsNone(contact_edge(a,b))
 def test_low_observability(self):
    a,b=synthetic('far_glass');self.assertIsNone(contact_edge(a,b))
 def test_smooth(self):
    f=np.arange(35);p=np.c_[300+2*f,350+.025*f*f]
    a,b=fragment('a',f[:18],p[:18]),fragment('b',f[17:],p[17:]);self.assertIsNone(contact_edge(a,b))
 def test_measured_only(self):
    a,b=synthetic('glass',missing=2);out=build([a,b],allow_contact=True)
    truth={q['frame']:q for q in a['observations']+b['observations']}
    for p in out['paths']:
        self.assertTrue(all(q==truth[q['frame']] for q in p['observations']))
if __name__=='__main__':unittest.main()
