import unittest
from continuous_match_understanding import behavior,timeline,motion_fragments,tagged
from continuous_player_pass import consensus
from serve_continuation import refine
class UnderstandingTest(unittest.TestCase):
    def test_partial_player_motion(self):
        rows=[dict(t=i*.2,players=[dict(trackletId=k,xy=[k,2.],side=-1,persistentId=None) for k in (1,2)]) for i in range(7)]
        states,events=behavior(rows)
        self.assertEqual(states[-1]['activity'],'quiet')
        self.assertFalse(any(e['confirmed'] for e in events))
    def test_missing_is_unknown(self):
        rows=[dict(t=0.,players=[]),dict(t=5.,players=[])]
        states,events=behavior(rows)
        self.assertEqual(states[-1]['activity'],'unknown')
        self.assertTrue(any(e['kind']=='player_observation_gap' for e in events))
    def test_conflicting_identity(self):
        p=dict(xy=[2,2],trackletId=1,persistentId='p0',conditionalTeam=0)
        a=dict(frame=0,players=[p]);b=dict(frame=0,players=[dict(p,persistentId='p1')])
        self.assertIsNone(consensus(a,b)['players'][0]['persistentId'])
    def test_serve_stays_unverified(self):
        q=tagged('serve_candidate',1.,interval=[1.,1.04],side=-1,ballTrack='a')
        b=[dict(t=1+i*.02,xyz=[3,2+i*.05,.5],track='a') for i in range(6)]
        self.assertEqual(refine([q],b)[0]['continuation']['status'],'preparation_or_unresolved')
        self.assertTrue(all(not e['scoreEligible'] for e in timeline(b,[],[],[q],2)))
if __name__=='__main__':unittest.main()
