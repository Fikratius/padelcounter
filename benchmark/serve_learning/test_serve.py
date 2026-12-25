"""Small tests without video, labels, credentials or ML libraries."""
import json
from pathlib import Path
import unittest

from predict import ServeProposer, geometry
from train import LOCK, fingerprints, grade, proposals, windows

SETUP = [[3, 2], [7, 6], [2, 18], [8, 19]]


class TestServe(unittest.TestCase):
    def test_end_and_id_invariance(self):
        reflected = [[10-x, 20-y] for x,y in reversed(SETUP)]
        self.assertEqual(geometry(SETUP), geometry(reflected))
        for players in [[], SETUP[:3], SETUP + [[1, 1]], None,
                        [[False, 1], *SETUP[1:]], [[0, float('nan')], *SETUP[1:]],
                        [[0, 17], *SETUP[1:]], [[1, 23], *SETUP[1:]]]:
            self.assertIsNone(geometry(players))

    def test_causal_and_advisory(self):
        stream = ServeProposer()
        n = stream.model['history']
        for _ in range(n-1):
            self.assertIsNone(stream.push(SETUP))
        self.assertIsNone(stream.push(None))
        events = [stream.push(SETUP) for _ in range(100)]
        self.assertEqual([i for i, e in enumerate(events) if e], [n-1])
        self.assertFalse(events[n-1]['scoreEligible'])
        self.assertFalse(events[n-1]['confirmed'])
        self.assertNotIn('winner', events[n-1])

    def test_labels_cannot_steer_proposals(self):
        rows = [(i, geometry(SETUP), 'serve') for i in range(100)]
        alt = [(i+450, x, 'forehand') for i,x,_ in rows]
        model = ServeProposer().model
        self.assertEqual(proposals(rows, model), [i-450 for i in proposals(alt, model)])

    def test_reference_and_one_to_one(self):
        rows = [(n, None, y) for n,y in enumerate(['serve','0','serve','smash','serve'])]
        self.assertEqual(windows(rows), [[0,2],[4,4]])
        result = grade(windows(rows), [1], 3)
        self.assertEqual((result['hits'],result['missed']), (1,1))
        self.assertEqual(grade([[0,2]], [0,1], None)['extra'], 1)

    def test_freeze(self):
        lock = json.loads(LOCK.read_text())
        self.assertEqual(lock['sha256'], fingerprints())
        self.assertLess(lock['train']['last']+45, lock['validation']['first'])
        file = Path(__file__).with_name('evaluation.json')
        if file.exists():
            self.assertEqual(json.loads(file.read_text())['sha256'],lock['sha256'])


if __name__ == '__main__':
    unittest.main()
