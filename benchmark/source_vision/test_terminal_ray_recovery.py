import unittest
from unittest.mock import patch
from terminal_ray_recovery import recover
class RecoveryTest(unittest.TestCase):
    def test_existing_and_recovered(self):
        def row(i,source=None):
            return dict(frame=i,t=i*.02,modes={'rate-aware':{'source':source}})
        def p(i):
            return dict(frame=i,gopro_frame=i,xyz=[3,9,.5],sep=.04,angle=.1)
        a=[dict(frame=i,t=i*.02,trackId=1,ball=[[20,30]]) for i in range(6)]
        b=[dict(frame=i,t=i*.02,trackId=2,ball=[[40,50]]) for i in range(6)]
        base=[row(i,{'p':p(i)} if i<3 or i==4 else None) for i in range(6)]
        b[5]['trackId']=3
        with patch('terminal_ray_recovery.at',return_value=0),patch('terminal_ray_recovery.pair',return_value=[p(3)]):
            extra,r=recover(base,a,b,[],{},.06,.1)
        self.assertEqual(list(extra),[3]);self.assertFalse(extra[3]['identityCertified'])
        self.assertEqual(r['counts']['alreadyPresent'],1)
        self.assertEqual(r['counts']['missingAnchorTrackB'],1)
if __name__=='__main__':unittest.main()
