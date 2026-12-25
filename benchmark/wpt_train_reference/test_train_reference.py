import json
import unittest
from .make import HERE, states, transitions


class TestFinalFReference(unittest.TestCase):
    def test_verified_transitions(self):
        rows = transitions()
        self.assertEqual(rows, json.loads((HERE / 'training.json').read_text()))
        self.assertEqual(len(rows), len(list(states())) - 2)
        self.assertEqual(len(rows), 75)
        self.assertEqual(sum(r['winner'] for r in rows), 35)
        self.assertFalse(any(r['from_s'] == 916 for r in rows))
        self.assertEqual(next(r['winner'] for r in rows if r['from_s'] == 960), 0)
        self.assertEqual(next(r['winner'] for r in rows if r['from_s'] == 113), 1)
        self.assertTrue(all(0 < r['to_s'] - r['from_s'] <= 3 for r in rows))
