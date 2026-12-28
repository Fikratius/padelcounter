"""Check independent scoring and rigid reflections without opening a match ledger."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark.twin.physics import make_episode
from . import plai_rig_match as fixture


class MatchTest(unittest.TestCase):
    def test_lets_preserve_first_or_second_service(self):
        match = fixture.Match()
        self.assertEqual(match.service(), (2, False))
        for attempt in ('let', 'serve_fault', 'let'):
            self.assertIsNone(match.add(attempt, None))
            self.assertEqual(match.service(), (2, False))
        self.assertEqual(match.add('serve_fault', None), 'near')
        self.assertEqual(match.service(), (2, True))
        self.assertFalse(match.second)
        match.add('serve_fault', None)
        match.add('net', 1)
        self.assertFalse(match.second)
        self.assertEqual(match.points, [1, 1])

    def test_golden_point_rotates_server(self):
        match = fixture.Match()
        for server in (2, 0, 3, 1):
            for i, winner in enumerate([-1, 1]*3+[-1]):
                self.assertEqual(match.service(), (server, (server < 2) != bool(i % 2)))
                match.add('volley', winner)
            self.assertEqual(match.points, [0, 0])
        self.assertEqual(match.games, [4, 0])
        self.assertEqual(match.service(), (2, False))

    def test_tiebreak_two_clear_and_next_set(self):
        match = fixture.Match()
        for winner in [-1, 1]*6:
            for _ in range(4):
                match.add('lob', winner)
        self.assertEqual(match.games, [6, 6])
        for server, winner in zip((2, 0, 0, 3, 3, 1, 1, 2, 2, 0, 0, 3, 3, 1), [-1, 1]*7):
            self.assertEqual(match.service()[0], server)
            match.add('volley', winner)
        self.assertEqual(match.sets, [0, 0])
        self.assertEqual(match.points, [7, 7])
        for _ in range(2):
            match.add('smash', -1)
        self.assertEqual(match.results, [[7, 6]])
        self.assertEqual(match.service(), (0, True))
        for winner in [1]*24+[-1]*24:
            match.add('double_bounce', winner)
        self.assertEqual(match.results, [[7, 6], [0, 6], [6, 0]])
        with self.assertRaises(ValueError):
            match.add('volley', 1)

    def test_diagonal_and_player_ids_survive_reflection(self):
        for i, server in enumerate(fixture.ORDER):
            for right in (False, True):
                clip = make_episode(5340+2*i+right, 'volley', 100)
                path, people, winner = fixture.orient(clip, server, right)
                strokes = [e for e in clip['events'] if e['kind'] in ('serve', 'hit')]
                serve, receiver, partner = strokes
                self.assertEqual(serve['player'], server)
                self.assertEqual(partner['player'], server ^ 1)
                self.assertEqual(receiver['player'], (2 if server < 2 else 0)+int(not right))
                self.assertEqual(serve['xyz'][0] > 5, right)
                self.assertEqual(serve['xyz'][1] < 10, server < 2)
                self.assertEqual(winner, -1 if server < 2 else 1)
                landing = next(e for e in clip['events'] if e['kind'] == 'floor')
                self.assertEqual(landing['xyz'][0] > 5, not right)
                self.assertEqual(landing['xyz'][1] > 10, server < 2)
                self.assertTrue(np.all(people[:, :2, 1] < 10))
                self.assertTrue(np.all(people[:, 2:, 1] > 10))
                self.assertEqual(len(path), len(people))
                self.assertLess(abs(len(path)/30-len(clip['xyz'])/100), 1/30)

    def test_unbroken_attempts_and_isolated_sensor_directory(self):
        # A separate seed block for test data, with a stub codec.
        def stub(root, scene, mount, width, workers):
            self.assertEqual((mount, width, scene['fps']), (1, 640, 30))
            self.assertEqual(len(scene['xyz']), len(scene['feet']))
            self.assertFalse(scene['scoreEligible'])
            root.mkdir()
            for name in (*fixture.FILES, 'truth.json'):
                (root/name).write_bytes(b'stub')

        with tempfile.TemporaryDirectory() as tmp, patch.object(fixture, 'FIRST', 28200), \
                patch.object(fixture, 'render_episode', stub):
            root = Path(tmp)/'synthetic'
            fixture.render(root)
            self.assertEqual({p.name for p in (root/'pixels').iterdir()}, set(fixture.FILES))
            reference = root/'private'/'reference.json'
            labels = json.loads(reference.read_text())['labels']
            self.assertEqual([e['seed'] for e in labels], list(range(28200, 28200+len(labels))))
            self.assertEqual(labels[-1]['kind'], 'point')
            self.assertTrue(all(a['t'] < b['t'] for a, b in zip(labels, labels[1:])))
            # Empty, frozen predictions must never get credit.
            forecast = Path(tmp)/'events.jsonl'
            forecast.write_bytes(b'')
            sha = fixture.digest(forecast)
            summary = fixture.evaluate(root, forecast, sha)
            self.assertEqual(summary['correct'], 0)
            self.assertEqual(summary['known'], sum(r['kind'] == 'point' for r in labels))
            self.assertEqual(summary['missedOrAmbiguous'], summary['known'])
            reference.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Reference mismatch'):
                fixture.evaluate(root, forecast, sha)

    def test_refuses_invalid_seal_before_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder)/'events.jsonl'
            bad.write_text('')
            with patch.object(fixture, 'series') as series:
                with self.assertRaisesRegex(ValueError, 'Digest mismatch'):
                    fixture.evaluate(Path(folder), bad, '0'*64)
                series.assert_not_called()


if __name__ == '__main__':
    unittest.main()
