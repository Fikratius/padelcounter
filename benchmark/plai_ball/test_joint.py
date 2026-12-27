import unittest

import numpy as np

from . import joint


class Joint(unittest.TestCase):
    def test_player_motion_required_to_bridge(self):
        observed = np.zeros(300,bool)
        observed[20:65]=observed[110:160]=observed[270:]=True
        values = np.zeros((60,2))
        values[3:12] = values[22:32] = values[53:] = 100
        self.assertEqual(joint.bridge(observed,values,30),([(20,64),(110,159)],True,0))
        values[12:22] = 100
        self.assertEqual(joint.bridge(observed,values,30),([(20,159)],True,1))
        self.assertEqual(joint.bridge(observed,values*0,30)[0],[])

    def test_reject_conflicting_votes(self):
        row = dict(reason=None,nearVote=.85,side='near')
        self.assertEqual(joint.decide(row,.21),(None,'inconsistent_signals'))
        self.assertEqual(joint.decide(row,None),('near',None))
        row.update(side=None,reason='weak_vote',nearVote=.52)
        self.assertEqual(joint.decide(row,.2),('far',None))
        self.assertEqual(joint.decide(row,.56),(None,'weak_vote'))
        row.update(reason='insufficient_context')
        self.assertEqual(joint.decide(row,.96),(None,'insufficient_context'))

    def test_power_batch_and_geometry(self):
        f = np.zeros((123,90,160,3),np.uint8)
        f[121:,:,:,0]=50
        self.assertEqual(np.flatnonzero(joint.power(f).sum(axis=1)).tolist(), [121])
        xy = np.array([[460,115],[460,345],[np.nan,np.nan]])
        np.testing.assert_allclose(joint.remap(xy,dict(midX=460,netY=115,baselineY=345)),
                                   [[480,258],[480,420],[np.nan,np.nan]])
