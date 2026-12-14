import unittest,numpy as np
from ball_identity import features,select,rank_track,continuity,select_chain,anchor_continuity
from mono_tracks import poly_fit
def fixture():
    rows=[];obs=[[],[]]
    for i in range(20):
        t=i/50
        # A true moving signal and an almost stationary recurring clutter path.
        p=[200+180*t,300+40*t,7];q=[500+i*.05,450,7]
        rows.append(dict(frame=i,t=t,candidates=[p,q]))
        for j,r in enumerate([p,q]):obs[j].append(dict(frame=i,t=t,index=j,uv=r[:2]))
    hs=[]
    for j,o in enumerate(obs):
        t=np.array([p['t'] for p in o]);c=float(t.mean());coef=poly_fit(t,np.array([p['uv'] for p in o]),c)
        hs.append(dict(id=str(j),observations=o,coef=coef.tolist(),center=c,score=.9 if j else .85,residual=0.,start=float(t[0]),end=float(t[-1])))
    return rows,hs
class Tests(unittest.TestCase):
 def test_identity(self):
    rows,hs=fixture();f=features(rows,None)
    a=select(hs,f,mode='identity');self.assertEqual(len(a['observed']),20);self.assertTrue(all(q['index']==0 for q in a['observed']))
    self.assertTrue(all(q['uv']==rows[q['frame']]['candidates'][q['index']][:2] and not q['confirmed'] for q in a['observed']))
    self.assertEqual(continuity(a['observed'])['longestSameTrackRun'],20)
 def test_ambiguity_and_missing_neural(self):
    rows,hs=fixture();f=features(rows,None)
    self.assertEqual(select(hs,f,mode='motion')['observed'],[])
    self.assertEqual(rank_track(hs[0],f,mode='identity')['score'],rank_track(hs[0],f,mode='appearance')['score'])
 def test_neural_support(self):
    rows,hs=fixture();neural={r['frame']:[dict(x=r['candidates'][0][0],y=r['candidates'][0][1],w=4,h=4,confidence=.8)] for r in rows}
    f=features(rows,None,neural);self.assertEqual(rank_track(hs[0],f)['neuralMatches'],20);self.assertEqual(rank_track(hs[1],f)['neuralMatches'],0)
 def test_chain(self):
    rows,hs=fixture();f=features(rows,None);z=select_chain(hs,f);self.assertEqual(z['status'],'hypothesis');self.assertTrue(all(q['index']==0 for q in z['selected']['observations']));self.assertEqual(len(z['localReserve']),2)
    marks=[(r['frame'],*r['candidates'][0][:2]) for r in rows[::5]];self.assertEqual(anchor_continuity(marks,z['selected'])['consecutiveCorrectMarks'],4)
 def test_empty(self):
    self.assertEqual(select([], {})['observed'],[])
if __name__=='__main__':unittest.main()
