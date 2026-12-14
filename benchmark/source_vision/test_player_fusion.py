import unittest
from player_fusion import fuse

class FusionTest(unittest.TestCase):
    def p(self,i,k):return dict(xy=[2+4*(i%2),3 if i<2 else 17],side=-1 if i<2 else 1,appearance=[float(j==i) for j in range(4)],trackletId=k)
    def test_fragment_and_overlap(self):
        rows=[dict(t=t,players=[self.p(i,i+1) for i in range(4)]) for t in (0.,.2,.4)]
        rows += [dict(t=t,players=[self.p(0,5),self.p(1,2),self.p(2,3),self.p(3,4)]) for t in (.6,.8,1.)]
        rows += [dict(t=t,players=[self.p(0,5),self.p(0,6)]) for t in (1.2,1.4,1.6)]
        out,r=fuse(rows);self.assertEqual(out[3]['players'][0]['persistentId'],'player-0');self.assertIsNone(out[-1]['players'][1]['persistentId']);self.assertEqual(r['rejected']['overlap_conflict'],1);self.assertFalse(r['scoreEligible'])
    def test_side_change_after_gap(self):
        rows=[dict(t=t,players=[self.p(i,i+1) for i in range(4)]) for t in (0.,.2,.4)]
        for t in (10.,10.2,10.4):
            ps=[self.p(i,i+5) for i in range(4)]
            for p in ps:p['xy'][1]=20-p['xy'][1];p['side']=-p['side']
            rows.append(dict(t=t,players=ps[::-1]))
        for bank in (False,True):
            out,r=fuse(rows,anchor_bank=bank);self.assertEqual(r['assignedTracklets'],8);self.assertEqual(r['fullRosterSamples'],6)
            self.assertEqual({p['conditionalTeam'] for p in out[-1]['players'] if p['side']==-1},{1})
            self.assertFalse(r['identityCertified'])
    def test_missing_roster(self):
        out,r=fuse([dict(t=0.,players=[self.p(0,1)])]);self.assertIsNone(out[0]['players'][0]['persistentId']);self.assertEqual(r['assignedDetections'],0)
if __name__=='__main__':unittest.main()
