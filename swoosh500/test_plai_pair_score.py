import io
import unittest

import numpy as np

from .plai_jerseys import SIZE, FILTER, classify, frames, roi
from .plai_pair_score import orientation, score, describe
from .plai_dead_ball import separate, net_end, fence_check


def shirts(k, near):
    return dict(tick=k, scoreEligible=False,
                green=[] if near is None else [[24, 261, 142 if near else 38]],
                black=[[50, 218, 32 if near else 130]])


def stream(values):
    return list(orientation(shirts(i, near) for i, near in enumerate(values)))


def event(t, side):
    return dict(t=t, availableAt=t+2.3, side=side, scoreEligible=False, evidence='motion')


class PairTests(unittest.TestCase):
    def test_masks(self):
        self.assertLess(FILTER.rindex('drawbox'), FILTER.index('scale='))
        background = np.full((270, 480, 3), [30, 40, 92], dtype=np.uint8)
        observed = background.copy()
        observed[50:60, 100:110] = [55, 180, 65]
        observed[25:35, 322:328] = [55, 180, 65]
        self.assertEqual(classify(observed, background, roi())['green'], [])
        observed[25:35, 210:217] = [55, 180, 65]
        observed[117:140, 242:258] = [16, 18, 19]
        result = classify(observed, background, roi())
        self.assertTrue(result['green'] and result['black'])

    def test_partial_stream(self):
        for n in [SIZE-1, SIZE+1]:
            with self.assertRaises(ValueError):
                list(frames(io.BytesIO(b'0'*n), 1))

    def test_switch_and_abstention(self):
        result = stream([0]*38+[1]*42+[None]*14)
        self.assertIsNone(result[4]['nearPair'])
        self.assertEqual(result[20]['nearPair'], 0)
        self.assertIsNone(result[40]['nearPair'])
        self.assertEqual(result[76]['nearPair'], 1)
        self.assertIsNone(result[-1]['nearPair'])
        self.assertEqual(describe(result, [])['switches'], 1)
        with self.assertRaises(ValueError):
            list(orientation([shirts(2, 0)]))

    def test_actual_switch_after_pause(self):
        result = stream([0]*36+[1]*44)
        first, second = score([event(2, 'near'), event(12, 'far')], result)
        self.assertEqual([first['pair'], second['pair']], [0, 0])
        self.assertEqual(second['provisional']['points'], ['30', '0'])
        self.assertFalse(second['provisional']['scoreCertified'])

    def test_no_invented_change_after_game(self):
        decisions = list(score([event(t, 'near') for t in range(2, 7)], stream([0]*43)))
        self.assertEqual(decisions[-1]['provisional']['points'], ['15', '0'])
        self.assertEqual(decisions[-1]['provisional']['games'], [1, 0])

    def test_order_and_unknown(self):
        order = stream([None]*20+[0]*28)
        calls = list(score([event(1., 'near'), event(5., 'far')], order))
        self.assertIsNone(calls[0]['pair'])
        self.assertEqual(calls[-1]['provisional']['status'], 'paused')
        with self.assertRaises(ValueError):
            list(score([event(6, 'far'), event(4, 'near')], order))
        with self.assertRaises(ValueError):
            list(score([dict(event(2, 'near'), scoreEligible=True)], order))


class DeadBallTests(unittest.TestCase):
    def test_previous_ball(self):
        a = np.stack([np.arange(18)/30, np.full(18, 436), np.linspace(68, 146, 18)], axis=1)
        b = np.array([[.61, 710, 287], [.65, 705, 292]])
        self.assertEqual(net_end(a, b)[1], 'near')
        self.assertIsNone(net_end(a, np.array([[.6, 438, 157]])))
        rows = [dict(frame=i, readyFrame=i+12, x=x, y=y, provenance='source_candidate',
                     scoreEligible=False) for i, (_, x, y) in enumerate(np.vstack([a, b]))]
        e = event(2., 'far')
        p, = separate([e], rows, [])
        self.assertEqual(p['side'], 'near')
        self.assertEqual(p['availableAt'], e['availableAt'])
        self.assertEqual(p['previous'], e)
        self.assertFalse(p['scoreEligible'])

    def test_floor_veto_requires_upward_impulse(self):
        trace = np.stack([np.arange(12)/30, np.full(12, 277), np.linspace(125, 224, 12)], axis=1)
        hit = dict(t=.34, bounceSide=None, x=277, y=224, preVelocity=[0, 9],
                   postVelocity=[1, -4], impulse=11)
        self.assertEqual(fence_check(trace, .2, [hit])[1], 'far')
        self.assertIsNone(fence_check(trace, .2, [dict(hit, postVelocity=[0, 4])]))

    def test_late_contact_and_future_spots(self):
        e = dict(event(1., 'near'), evidence='possible_direct_fence')
        rows = [dict(frame=i, readyFrame=i+12, x=277, y=200, scoreEligible=False,
                     provenance='source_candidate') for i in range(20, 140)]
        b = dict(t=1.2, availableAt=3.6, bounceSide=None, x=277, y=224, preVelocity=[0, 9],
                 postVelocity=[1, -4], impulse=11, scoreEligible=False, provenance='source_floor_candidate')
        self.assertEqual(list(separate([e], rows, [b])), [e])
        self.assertEqual(list(separate([e], rows[:60], [])), [e])
        with self.assertRaises(ValueError):
            list(separate([e], rows, [dict(b, scoreEligible=True)]))
