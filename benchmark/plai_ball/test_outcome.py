"""Synthetic trajectory and response controls, not measures of match accuracy."""
import unittest
import numpy as np

from .outcome import decide


def fixture(near=True):
    scores = np.zeros((95,12,3),np.float32)
    scores[:,:,0] = -4
    scores[52:60,0] = [[2,960,290+20*i if near else 250-16*i] for i in range(8)]
    frames = np.zeros((19,90,160,3),np.uint8)
    y = 50 if near else 31
    # Motion persists for two changes and then settles.
    frames[12,y:y+6,80:87,0] = 200
    row = dict(start=0.,t=59/30,nearVote=.46 if near else .54,ballNearVote=.5,
               reason='weak_vote',side=None)
    return scores,frames,row


def single(scores,frames,row,cuts=()):
    result, = decide([(0,59,0)],[row],scores,frames,cuts,30)
    return result


class Outcome(unittest.TestCase):
    def test_directed_approach_and_delayed_local_response(self):
        for near, expected in ((True,'far'),(False,'near')):
            scores,frames,row = fixture(near)
            before = row.copy()
            result = single(scores,frames,row)
            self.assertEqual(result,dict(row,side=expected,reason=None))
            self.assertEqual(row,before)
            self.assertIsNot(row,result)
            frames.fill(0)
            self.assertIsNone(single(scores,frames,row)['side'])

    def test_no_crossing_cuts_or_future_rallies(self):
        scores,frames,row = fixture()
        self.assertEqual(single(scores,frames,row,[65])['reason'],'incomplete_response')
        self.assertIsNone(single(scores,frames[:17],row)['side'])
        scores[65:73,0] = scores[52:60,0]
        self.assertEqual(single(scores,frames,row)['reason'],'renewed_flight')
        scores[65:73,0,0] = -4
        frames[18:] = 255
        self.assertEqual(single(scores,frames,row)['side'],'far')

    def test_static_or_two_competing_flights(self):
        scores,frames,row = fixture()
        row.update(side='far',reason=None,nearVote=.21,ballNearVote=.12)
        scores[:,1] = scores[:,0]
        scores[:,1,1] += 145
        self.assertEqual(single(scores,frames,row)['reason'],'uncertain_flight')
        scores[52:60,0,2] = 430
        scores[:,1,0] = -4
        self.assertIsNone(single(scores,frames,row)['side'])

    def test_no_override_of_context_or_opposed_votes(self):
        scores,frames,row = fixture()
        for reason in ('insufficient_context','prolonged_activity','inconsistent_signals'):
            self.assertEqual(single(scores,frames,dict(row,reason=reason))['reason'],reason)
        row.update(side='near',nearVote=.84,reason=None)
        self.assertEqual(single(scores,frames,row)['reason'],'inconsistent_signals')

    def test_prior_winner_cannot_break_a_tie(self):
        scores, frames, row = fixture()
        windows = [(0,59,0),(95,154,0)]
        scores = np.concatenate([scores,scores])
        frames = np.concatenate([frames,frames])
        weak = dict(row,start=95/30,t=154/30,nearVote=.5)
        for side in ('near','far'):
            previous = dict(row,side=side,reason=None,nearVote=.8 if side=='near' else .2)
            result = decide(windows,[previous,weak],scores,frames,[],30)
            self.assertEqual(result[1],weak)

    def test_lateral_requires_both_votes_and_local_settling(self):
        scores,frames,row = fixture()
        scores[52:60,0,1] = np.arange(890,970,10)
        scores[52:60,0,2] = 430
        self.assertIsNone(single(scores,frames,row)['side'])
        row.update(side='far',nearVote=.31,ballNearVote=.22,reason=None)
        self.assertEqual(single(scores,frames,row)['side'],'far')
        frames[[14,16],50:56,80:87,0] = 200
        self.assertIsNone(single(scores,frames,row)['side'])

    def test_receding_and_ongoing_motion(self):
        scores,frames,row = fixture()
        scores[52:60,0,2] = np.arange(570,410,-20)
        self.assertEqual(single(scores,frames,row)['reason'],'outgoing_flight')
        scores,frames,row = fixture()
        frames[[15,17],28:35,93:101,0] = 200
        frames[[15,17],50:57,94:101,0] = 200
        self.assertEqual(single(scores,frames,row)['reason'],'ongoing_motion')
