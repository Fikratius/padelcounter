import unittest

from .plai_rig_play import combine, interrupted


class PlayClock(unittest.TestCase):
    def setUp(self):
        self.group = dict(t=8., start=3., end=8., availableAt=10.6,
                          side=None, halves=3, half=-1, raysTicks=26,
                          height=.32, lowest=.06, swing=.34, lateral=.27, tailTicks=7,
                          toward=3, serve=False, weakServe=False,
                          evidence='lost_high', scoreEligible=False)
        self.peak = dict(t=10., availableAt=14.2)
        self.call = dict(self.group, side='far', evidence='lost_flight')

    def test_no_flip_from_players(self):
        def result(side):
            return list(combine([self.group], [self.call], [],
                                [dict(self.peak, side=side)], 20))
        self.assertEqual(result('near'), result('far'))
        e, = result('near')
        self.assertEqual((e['t'],e['side']), (10.,'far'))
        self.assertGreaterEqual(e['availableAt'], self.peak['availableAt'])
        self.assertFalse(e['scoreEligible'])

    def test_wait_no_eof_or_late_vote(self):
        for peak, until in [(self.peak, 14.9), (dict(self.peak, availableAt=15.5), 20.)]:
            self.assertFalse(list(combine([self.group], [self.call], [], [peak], until)))

    def test_cannot_move_contact(self):
        hit = dict(self.call, evidence='uncleared_net')
        self.assertEqual(list(combine([self.group], [hit], [], [self.peak], 20.)), [hit])

    def test_no_stationary_transfer_or_declared_first_fault(self):
        for g in [dict(self.group, halves=2, swing=.05),
                  dict(self.group, halves=2, weakServe=True, height=-.12, swing=.02)]:
            self.assertFalse(interrupted(g, None, self.call, None, self.peak))
            self.assertFalse(interrupted(g, None, None, None, self.peak))
        self.assertFalse(interrupted(dict(self.group, serve=True), None, None, None, self.peak))

    def test_prior_exchange_required_for_edge(self):
        dropped = dict(self.call, reason='unresolved_service_pair')
        g = dict(self.group, lowest=-.20, halves=1)
        self.assertFalse(interrupted(g, None, None, dropped, self.peak))
        previous = dict(self.group, end=2.)
        e = interrupted(g, previous, None, dropped, self.peak)
        self.assertEqual((e['side'], e['evidence']), ('far', 'edge_pair'))
        self.assertFalse(interrupted(g, previous, None, dict(dropped, reason='rearm'), self.peak))
