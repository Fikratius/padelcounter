import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_rig_opening import Opening, formation, gate


FOUR = [(-1, 3, 2), (-1, 7, 8), (1, 2, 16), (1, 8, 16)]


class OpeningTests(unittest.TestCase):
    def test_mirror(self):
        self.assertEqual(formation(FOUR), -1)
        self.assertEqual(formation([(-s, x, 20-y) for s, x, y in FOUR]), 1)
        self.assertIsNone(formation(FOUR[:-1]))
        self.assertIsNone(formation([(-1, 6, 2), *FOUR[1:]]))

    def test_no_suppression_in_running_match(self):
        o = Opening()
        for i in range(20):
            o.observe([] if i < 9 else FOUR, i/5)
        self.assertTrue(o.accept(dict(start=0)))
        self.assertIsNone(o.armed)

    def test_arrival_and_unstable_formation(self):
        o = Opening()
        for i in range(6):
            o.observe([FOUR[1]], i/5)
        for i in range(4):
            o.observe(FOUR, 2+i/5)
        o.observe(FOUR[:-1], 3)
        self.assertFalse(o.accept(dict(start=2)))
        for i in range(5):
            o.observe(FOUR, 4+i/5)
        self.assertFalse(o.accept(dict(start=4.7)))
        self.assertTrue(o.accept(dict(start=5)))

    def test_no_future_formation_for_earlier_warmup(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'optical'
            with path.open('w') as f:
                for i in range(12):
                    row = [FOUR[1]] if i < 6 else FOUR
                    ps = [dict(side=s, xy=[x,y], observed=True) for s,x,y in row]
                    print(json.dumps(dict(players=dict(readyAt=i/5, players=ps))),file=f)
            old, new = dict(start=.5,availableAt=1.6), dict(start=2.2,availableAt=3.)
            self.assertEqual(gate(path,[old,new])[:2], ([new],[old]))
            self.assertEqual(gate(path,[old])[2].phase, 'arrival')
