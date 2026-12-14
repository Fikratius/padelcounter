import unittest
from serve_gap_audit import bracket
from serve_departure_audit import flight,context,grade
from player_far_crop_ab import merge
class ServeAudit(unittest.TestCase):
    def test_bracket(self):
        pre=[dict(t=t,xyz=[3,2,.75],track='a',readyAt=t+.1) for t in (0.,.02,.04)]
        post=[dict(t=t,xyz=[3+2*(t-.06),2+14*(t-.06),.75+2*(t-.06)-4.905*(t-.06)**2],track='b',readyAt=t+.1) for t in (.24,.28,.32,.36)]
        ps=dict(t=.04,players=[dict(xy=[3,2],side=-1),dict(xy=[7,5],side=-1),dict(xy=[7,18],side=1),dict(xy=[3,15],side=1)])
        q=bracket(pre,post,ps)
        self.assertIsNotNone(q);self.assertEqual(q['interval'],[.04,.24]);self.assertFalse(q['confirmed']);self.assertFalse(q['scoreEligible'])
        self.assertIsNone(bracket(pre,post,dict(ps,players=ps['players'][:3])))
        self.assertIsNone(bracket(pre,[dict(r,xyz=[3,2,.7]) for r in post],ps))
    def test_reference_boundary(self):
        r=grade([],dict(rows=[dict(id=1,start=10)]),[dict(t=0),dict(t=10),dict(t=10.2)])
        self.assertEqual(r['authorStartWindows'],1)
    def test_merge_duplicates(self):
        p=dict(box=[0,0,10,20],xy=[3,17],score=.9)
        q=dict(box=[1,1,10,20],xy=[3.1,17],score=.7)
        r=dict(box=[30,1,10,20],xy=[7,17],score=.8)
        self.assertEqual(merge([p],[q,r]),[p,r])
if __name__=='__main__':unittest.main()
