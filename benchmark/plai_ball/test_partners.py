"""Synthetic coverage for uncalibrated pair movement and early match ends."""
import unittest
from unittest.mock import patch

import numpy as np

from . import partners as p


class Partners(unittest.TestCase):
    def test_masked_constant_empty_and_insufficient_evidence(self):
        x=np.zeros((90,90,160,3),np.uint8)
        with self.assertRaises(ValueError):
            p._shape(x[:12])
        sy,sx=p.projection()
        x[30:50, ((sx<56)&(sy<26))|((sx>=104)&(sy<14))]=255
        self.assertTrue(np.isnan(p._shape(x)).all())
        self.assertEqual(p.decisions(np.empty((0,2,2)),[]),[])
        stationary=np.ones((10,2,2))
        for row in p.decisions(stationary,np.arange(10)):
            self.assertIsNone(row['side'])
            self.assertTrue(row['weak'])

    def test_columns_use_only_position_and_court_width(self):
        shapes=np.zeros((100,2,2))
        shapes[18:30,0]=[.45,-12]
        shapes[33:54,0]=[.12,-10]
        shapes[33:52,1]=np.nan
        result=p._features(shapes,[.5,5,16])
        np.testing.assert_allclose(result[1,0],[.33,-12])
        self.assertTrue(np.isnan(result[[0,2]]).all())
        self.assertTrue(np.isnan(result[1,1]).all())

    def test_exchange_ends_changes_winner_without_player_id(self):
        rng=np.random.default_rng(3)
        shape=rng.random((60,2,2))
        vote=rng.random(60)
        first=p.decisions(shape,vote)
        second=p.decisions(shape[:,::-1],1-vote)
        for a,b in zip(first,second,strict=True):
            self.assertAlmostEqual(a['margin'],-b['margin'])
            self.assertEqual(b['side'],dict(near='far',far='near').get(a['side']))
        # Changing camera scales separately does not change within-end order.
        self.assertEqual(first,p.decisions(shape*[[1,2],[3,4]],vote))

    def test_visibility_not_a_point_and_never_extend_a_finished_match(self):
        src=dict(method='plai-partners-v1',changeEnds=False,scenarioOnly=True,
                 rules=dict(format='golden',setsToWin=2),scoreCertified=False,
                 points=[dict(t=i+2,cues=[None,.6 if i else None,None]) for i in range(51)])
        doc=p.position(src)
        self.assertEqual(doc['excludedForVisibility'],1)
        self.assertEqual(doc['projectedFromZero']['pointCount'],48)
        self.assertEqual(doc['blockedBy']['reason'],'after_match_end')
        self.assertFalse(doc['scoreCertified'] or doc['projectedFromZero']['finished'])
        self.assertEqual(len(src['points']),51)

    def test_no_external_score_or_manual_adjustment(self):
        mini=np.zeros((180,90,160,3),np.uint8)
        source=dict(method='plai-transfer-v1',cuts=[],changeEnds=False,wallMask=[.65,0,.35,.15],
                    audioUsed=False,mask=[0,0,.35,.28],overlayMasked=True,duration=30,
                    referenceProvided=False,rules=dict(format='golden',setsToWin=2),
                    points=[dict(t=7,nearVote=.8,side='near',team=0)])
        for updates in [dict(cuts=[1]),dict(referenceProvided=True),dict(wallMask=[]),
                        dict(changeEnds=True),dict(audioUsed=True),dict(overlayMasked=False),
                        dict(manual=True)]:
            with self.assertRaises(ValueError):
                p.forecast(mini,dict(source,**updates))
        with patch('benchmark.plai_review.audit.crops',side_effect=AssertionError):
            result=p.forecast(mini,source)
        self.assertIsNone(result['points'][0]['side'])
        self.assertFalse(result['complete'] or result['scoreEligible'] or result['scoreCertified'])
