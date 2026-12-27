import json
import unittest

from .scorecard import build


GOLDEN = dict(format='golden', setsToWin=2)
ADV = dict(format='advantage', setsToWin=2)


def events(sides):
    return [dict(t=float(i), side={'n': 'near', 'f': 'far', '?': None}[s])
            for i, s in enumerate(sides)]


def games(winners):
    """Sequence of straight games in the first set, relative to the opening end."""
    near, result = 0, ''
    for i, winner in enumerate(winners):
        result += ('n' if int(winner) == near else 'f') * 4
        if i % 2 == 0:
            near ^= 1
    return result


class Scorecard(unittest.TestCase):
    def test_never_chooses_unknown_or_uses_input_team(self):
        points = events('nnn?nnn')
        for p in points:
            p.update(team=1, winner=1, nearVote=.999)
        original = json.dumps(points)
        card = build(points, GOLDEN)
        self.assertEqual(json.dumps(points), original)
        self.assertEqual(card['uniquePrefix'], 3)
        self.assertEqual(card['firstAmbiguous'], dict(t=3, index=3))
        row = card['timeline'][3]
        self.assertEqual(row['states'], 2)
        self.assertIsNone(row['winnerTeam'])
        self.assertIsNone(row['nearTeam'])
        self.assertIsNone(row['games'])
        self.assertEqual(row['sets'], [0, 0])
        self.assertEqual(len(card['end']['examples']), 2)
        self.assertFalse(card['scoreCertified'] or card['scoreEligible'])
        self.assertEqual(json.loads(json.dumps(card)), card)

    def test_merge_recovered_consensus(self):
        # At 40-40 in advantage mode, two abstentions that split the points
        # have two paths to the very same deuce state.
        c = build(events('nnnfff??'), ADV)
        self.assertEqual(c['end']['states'], 3)
        self.assertEqual(c['abstentions'], 2)
        self.assertEqual(build(events('nnnfffn'), ADV)['end']['points'], ['AD', '40'])
        self.assertEqual(build(events('nnnfffn'), GOLDEN)['end']['games'], [1, 0])
        c = build(events('?' * 30), GOLDEN)
        self.assertLess(c['peakStates'], 1000)
        self.assertIsNone(c['blockedBy'])

    def test_cuts_preserve_score_but_break_binding(self):
        c = build(events('nnnnff'), GOLDEN, [4])
        self.assertEqual(c['timeline'][3]['nearTeam'], 1)
        self.assertEqual(c['timeline'][3]['nextServerRelativeToFirst'], 1)
        self.assertTrue(c['timeline'][4]['cut'])
        self.assertEqual(c['end']['states'], 2)
        self.assertIsNone(c['end']['points'])
        self.assertEqual(c['end']['games'], [1, 0])
        self.assertEqual(c['uniquePrefix'], 4)
        self.assertIsNone(build(events('n'), GOLDEN, [2])['end']['nearTeam'])

    def test_tiebreak_and_next_server(self):
        # After 12 games, the original pair is near again. It wins 7-0.
        c = build(events(games('01' * 6) + 'nnnnnnfn'), GOLDEN)
        rows = c['timeline'][47:]
        self.assertEqual([r['nextServerRelativeToFirst'] for r in rows[:8]],
                         [0, 1, 1, 0, 0, 1, 1, 1])
        self.assertEqual([r['nearTeam'] for r in rows[:8]], [0]*6+[1, 0])
        self.assertEqual(c['end']['setScores'], [[7, 6]])
        self.assertEqual(c['end']['points'], ['15', '0'])
        # 7-5 at the 12th point changes ends once, not twice.
        r = build(events(games('01' * 6) + 'nnnfff' + 'ffffnn'), GOLDEN)['end']
        self.assertEqual(r['setScores'], [[7, 6]])
        self.assertEqual(r['nearTeam'], 0)

    def test_terminal_paths_and_contradiction(self):
        rules = dict(format='golden', setsToWin=1)
        start = games('0' * 6)
        first = build(events(start), rules)
        self.assertEqual(first['end']['matchWinner'], 0)
        self.assertIsNone(first['end']['nextServerRelativeToFirst'])
        c = build(events(start + 'n'), rules)
        self.assertEqual(c['blockedBy']['reason'], 'after_match_end')
        self.assertIsNone(c['end'])
        self.assertEqual(c['uniquePrefix'], 24)
        c = build(events(start[:-1] + '?f'), rules)
        self.assertEqual(c['discardedEarlyEnds'], 1)
        self.assertEqual(c['timeline'][-2]['finishedStates'], 1)
        self.assertIsNone(c['timeline'][-2]['finished'])
        self.assertTrue(c['end']['agreed'])
        self.assertEqual(c['uniquePrefix'], 23)
        self.assertIsNone(c['timeline'][-2]['winnerTeam'])

    def test_fixed_ends_straight_sets(self):
        points = events('n' * 48)
        card = build(points, GOLDEN, change_ends=False)
        self.assertFalse(card['assumptions']['changeEnds'])
        self.assertEqual(card['end']['setScores'], [[6, 0], [6, 0]])
        self.assertEqual(card['end']['matchWinner'], 0)
        self.assertEqual(card['uniquePrefix'], 48)
        self.assertTrue(all(row['nearTeam'] == 0 for row in card['timeline'][:-1]))
        self.assertEqual(card['timeline'][3]['nextServerRelativeToFirst'], 1)
        self.assertEqual(card['timeline'][7]['nextServerRelativeToFirst'], 0)
        self.assertEqual(build(points, GOLDEN), build(points, GOLDEN, change_ends=True))
        self.assertTrue(build(points, GOLDEN)['assumptions']['changeEnds'])
        self.assertFalse(build(points, GOLDEN)['end']['finished'])

    def test_fixed_ends_tiebreak_and_cuts(self):
        # 6-6 in games, 7-0 tiebreak, then the near team wins a new point.
        points = events('nnnnffff' * 6 + 'n' * 8)
        card = build(points, ADV, change_ends=False)
        self.assertTrue(all(row['nearTeam'] == 0 for row in card['timeline']))
        self.assertEqual(card['end']['setScores'], [[7, 6]])
        self.assertEqual(card['end']['points'], ['15', '0'])
        self.assertEqual([r['nextServerRelativeToFirst'] for r in card['timeline'][47:55]],
                         [0, 1, 1, 0, 0, 1, 1, 1])
        cut = build(points, ADV, [55], change_ends=False)
        self.assertEqual(cut['end']['states'], 2)
        self.assertIsNone(cut['end']['points'])
        for bad in (1, 0, None, 'false'):
            with self.assertRaises(ValueError):
                build([], GOLDEN, change_ends=bad)

    def test_validation(self):
        for bad in ([{'t': 0}], [{'t': 1, 'side': 'home'}], events('n')*2,
                    [{'side': None, 't': float('nan')}], [{'side': None, 't': -1}]):
            with self.assertRaises(ValueError):
                build(bad, GOLDEN)
        for bad in ([2, 1], [float('inf')], [-1], [True]):
            with self.assertRaises(ValueError):
                build([], ADV, bad)
        with self.assertRaises(ValueError):
            build([], dict(format='advantage', setsToWin=True))
        self.assertEqual(build([], GOLDEN)['end']['games'], [0, 0])
