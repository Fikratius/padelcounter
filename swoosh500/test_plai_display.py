"""Synthetic streaming checks. No detector, media or external services."""
import json
import unittest

from .plai_display import Display


class DisplayTests(unittest.TestCase):
    @staticmethod
    def feed(display, sequence):
        now = display.snapshot()['t']
        start = 0 if now is None else now + 1
        return [display.push(start + i, {'n': 'near', 'f': 'far', '?': None}[s])
                for i, s in enumerate(sequence)]

    def test_zero_serve_replays_and_abstention(self):
        d = Display()
        initial = d.snapshot()
        self.assertEqual(initial['points'], ['0', '0'])
        self.assertIsNone(initial['t'])
        self.assertEqual(initial['nearTeam'], 0)
        d.push(0, 'far')
        for t, kind, side in [(1, 'first_fault', 'near'), (1.01, 'let', None)]:
            row = d.push(t, side, kind=kind)
            self.assertEqual(row['status'], 'live')
            self.assertEqual(row['pointCount'], 1)
            self.assertEqual(row['points'], ['0', '15'])
            self.assertFalse(row['awarded'])
            self.assertIsNone(row['team'])
        for row in self.feed(d, '?nnff'):
            self.assertEqual(row['status'], 'paused')
            self.assertFalse(row['awarded'])
            self.assertIsNone(row['nearTeam'])
            self.assertEqual(row['points'], ['0', '15'])
            self.assertEqual(row['pointCount'], 1)
        self.assertEqual(initial['points'], ['0', '0'])

    def test_golden_point_and_advantage(self):
        golden = self.feed(Display(), 'nnnfffn')[-1]
        self.assertEqual(golden['games'], [1, 0])
        self.assertEqual(golden['nearTeam'], 0)
        adv = self.feed(Display(golden=False), 'nnnfffnfff')
        self.assertEqual(adv[6]['points'], ['AD', '40'])
        self.assertEqual(adv[7]['points'], ['40', '40'])
        self.assertEqual(adv[8]['points'], ['40', 'AD'])
        self.assertEqual(adv[9]['games'], [0, 1])

    def test_regular_end_changes_and_tiebreak_boundary(self):
        d = Display(change_ends=True)
        # Alternate game winners and switch physical ends after each odd game.
        rows = self.feed(d, 'nnnnnnnnffffffff' * 3)
        self.assertEqual([rows[i]['nearTeam'] for i in (3, 7, 11, 15)], [1, 1, 0, 0])
        self.assertEqual(rows[-1]['games'], [6, 6])
        self.assertEqual(rows[-1]['nearTeam'], 0)
        tie = self.feed(d, 'nnnnffnnnfff')
        self.assertEqual(tie[5]['points'], ['4', '2'])
        self.assertEqual(tie[5]['nearTeam'], 1)
        self.assertEqual(tie[8]['points'], ['4', '5'])
        self.assertEqual(tie[-1]['setScores'], [[7, 6]])
        self.assertEqual(tie[-1]['nearTeam'], 0)
        self.assertEqual(tie[-1]['games'], [0, 0])
        self.assertEqual(self.feed(d, 'f')[0]['team'], 1)

    def test_end_is_sticky_and_past_publications_are_independent(self):
        d = Display()
        rows = self.feed(d, 'n' * 24 + 'f' * 24 + 'n' * 24)
        self.assertEqual(rows[23]['setScores'], [[6, 0]])
        last = rows[-1]
        self.assertEqual(last['status'], 'finished')
        self.assertTrue(last['awarded'])
        self.assertEqual(last['team'], 0)
        self.assertEqual(last['sets'], [2, 1])
        self.assertEqual(last['setScores'], [[6, 0], [0, 6], [6, 0]])
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertTrue(all(r['estimated'] and not r['scoreCertified'] for r in rows))
        last['setScores'][0][0] = 99
        last['sets'].clear()
        self.assertEqual(d.snapshot()['setScores'][0], [6, 0])
        self.assertEqual(d.snapshot()['sets'], [2, 1])
        self.assertEqual(d.push(72, None, kind='let')['status'], 'finished')
        for row in self.feed(d, 'nf?'):
            self.assertEqual(row['status'], 'contradiction')
            self.assertFalse(row['awarded'])
            self.assertEqual(row['sets'], [2, 1])
            self.assertEqual(row['pointCount'], 72)

    def test_validation_never_advances_clock_on_rejection(self):
        for args in [dict(golden=1), dict(sets_to_win=True), dict(sets_to_win=4),
                     dict(change_ends='false')]:
            with self.assertRaises(ValueError):
                Display(**args)
        d = Display(sets_to_win=1)
        first = d.push(1.25, 'near')
        for t in (None, '2', True, -1, 0, 1.25, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                d.push(t, 'near')
        with self.assertRaises(ValueError):
            d.push(2, 'left')
        with self.assertRaises(ValueError):
            d.push(2, 'far', kind='guess')
        self.assertEqual(d.snapshot(), first)
        self.assertEqual(d.push(2, 'near')['points'], ['30', '0'])
        self.assertEqual(self.feed(d, 'n' * 22)[-1]['status'], 'finished')
