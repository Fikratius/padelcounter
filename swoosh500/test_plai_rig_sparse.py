from dataclasses import replace
import unittest

from .plai_rig_bounce import Sample
from .plai_rig_sparse import assess_tail


def samples(side):
    return [Sample(i/30, side, .12+.20*(i%6)/5, .32*i/90, ('a','b')) for i in range(91)]


class SparseTest(unittest.TestCase):
    def setUp(self):
        self.group = dict(start=0., end=3., availableAt=5.5, half=-1,
                          evidence='isolated_flight', raysTicks=91, span=.3,
                          serve=False, weakServe=False, impact=None, halves=1,
                          tailTicks=20, swing=.35, lateral=.32, toward=0, height=.19)

    def test_both_directions(self):
        for half, winner in ((1, 'near'), (-1, 'far')):
            event = assess_tail(dict(self.group, half=half), samples(half))
            self.assertEqual(event['side'], winner)
            self.assertFalse(event['confirmed'] or event['scoreEligible'])

    def test_ambiguous_or_short_rejected(self):
        for changes in (dict(serve=True), dict(weakServe=True), dict(toward=4),
                        dict(swing=.1), dict(start=1.), dict(halves=2),
                        dict(impact='net'), dict(raysTicks=14)):
            self.assertIsNone(assess_tail(dict(self.group, **changes), samples(-1)))
        self.assertIsNone(assess_tail(self.group, samples(-1)[-40:]))
        self.assertIsNone(assess_tail(self.group, samples(1)[:40]+samples(-1)[40:]))
        self.assertIsNone(assess_tail(self.group, [replace(p, slope=.2) for p in samples(-1)]))

    def test_rare_return_needs_established_exchange(self):
        group = dict(self.group, evidence='lost_high', halves=6)
        history = samples(1)[:-9]+samples(-1)[-9:]
        self.assertEqual(assess_tail(group, history)['evidence'], 'partial_return')
        self.assertIsNone(assess_tail(dict(group, halves=2), history))
        self.assertIsNone(assess_tail(dict(group, height=.5), history))
