"""End-of-exchange conditions from synthetic 30 Hz observations."""
import unittest

import numpy as np

from swoosh500.plai_exchange import adjust, late_touch, rear_floor, switched_ball


def track(t, y):
    return np.c_[t, t*0+402, y]


def event(**fields):
    return dict(dict(t=4., side='far', evidence='motion', availableAt=6.3,
                     margin=-.25, scoreEligible=False), **fields)


class TestExchange(unittest.TestCase):
    def test_short_landing_after_motion_and_continuation(self):
        t = np.arange(70, 165)/30
        a = track(t, np.where(t < 4., 182, 110))
        b = dict(t=4.4, x=360, y=115, bounceSide='far',
                 preVelocity=[0, 3], postVelocity=[0, -2])
        self.assertEqual(late_touch(event(), 4, a, [b])[:2], (4.4, 'near'))
        self.assertIsNone(late_touch(event(availableAt=5.4), 4, a, [b]))
        self.assertIsNone(late_touch(event(margin=-1.), 4, a, [b]))
        a[-7, 2] = 198
        self.assertIsNone(late_touch(event(), 4, a, [b]))

    def test_unsupported_transfer_and_late_net_serve(self):
        group = dict(start=1., end=4., server=None, availableAt=6.3, repeated=False)
        a = track(np.arange(30, 121)/30, np.linspace(65, 220, 91))
        e = event(t=3.9, evidence='mesh_settled')
        s = dict(half='near', launch=dict(t=3.2), availableAt=4.5)
        self.assertEqual(adjust(group, e, [], a, a, [], [])[1], 'isolated_transfer')
        self.assertEqual(adjust(group, e, [s], a, a, [], [])[1], 'likely_first_net_fault')
        self.assertEqual(adjust(dict(group, repeated=True), e, [s], a, a, [], []), (e, None))
        a[-3:, 2] = 75
        self.assertEqual(adjust(group, e, [dict(s, availableAt=7.)], a, a, [], []), (e, None))

    def test_floor_order_requires_prior_contact_and_timely_support(self):
        t = np.arange(24, 160)/30
        a = track(t, np.where(t < 3, 270+82*t, 516))
        e = event(side='near', evidence='possible_direct_fence')
        g = dict(status='hypothesis', order='floor_then_glass', exitFrame=90, returnFrame=99,
                 evidenceReadyFrame=125)
        b = dict(t=2.3, bounceSide='near', y=320, preVelocity=[7, 16])
        self.assertEqual(rear_floor(e, 4, a, [b], [g])[:2], (3., 'far'))
        self.assertIsNone(rear_floor(e, 4, a, [], [g]))
        for gap in (dict(g, evidenceReadyFrame=188), dict(g, status='uncertain'),
                    dict(g, order='glass_then_floor')):
            self.assertIsNone(rear_floor(e, 4, a, [b], [gap]))
        a[90, 2] = 100
        self.assertIsNone(rear_floor(e, 4, a, [b], [g]))

    def test_discontinuous_return_requires_diagonal_serve_and_two_cues(self):
        t = np.arange(30, 130)/30
        a = track(t, np.where(t < 3.5, 94., 309.))
        s = dict(half='near', launch=dict(t=1.), imageSide='left')
        e = event(evidence='floor_hint')
        b = dict(t=2., x=520, y=106, bounceSide='far')
        hits = [b, dict(b, t=3.)]
        self.assertEqual(switched_ball(s, e, 4, a, hits)[:2], (3., 'near'))
        self.assertIsNone(switched_ball(s, e, 4, a, [b]))
        self.assertIsNone(switched_ball(dict(s, imageSide='right'), e, 4, a, hits))
        a[:, 2] = 93
        self.assertIsNone(switched_ball(s, e, 4, a, hits))


if __name__ == '__main__':
    unittest.main()
