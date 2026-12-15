"""Independent scoring controls with a mixed game reaching advantage."""
import unittest

from check_end_game import compare


def example():
    reference, rallies = [], []
    before = '2:3 0:0'
    states = ('15:0', '15:15', '30:15', '30:30', '40:30', '40:40', '40:AD', '0:0')
    for i, points in enumerate(states):
        top = i in (0, 2, 4)
        after = ('2:4 ' if i == 7 else '2:3 ') + points
        t = 10 + 20*i
        reference.append(dict(event=i+1, set=1, time_seconds=t+(10 if i else 0),
                              winner_team='top' if top else 'bottom',
                              score_before=before, score_after=after))
        rallies.append(dict(start=t-5, t=t, readyAt=t+1.5, winnerSide=1 if top else -1, credited=True,
                            displayPoints=points.split(':'), games=[0, int(i == 7)]))
        before = after
    return dict(start=0, end=165, nearTeam=1, rallies=rallies), reference


class GameCheck(unittest.TestCase):
    def test_inclusive_lags_and_half_open_window(self):
        p, ref = example()
        check = compare(p, [*ref, dict(time_seconds=165)])
        self.assertTrue(check['success'])
        self.assertEqual(check['longestCorrectRun'], 8)
        self.assertEqual(check['maxDelaySeconds'], 1.5)
        self.assertIsNone(check['firstServeErrors'])
        ref[-1]['time_seconds'] += .01
        check = compare(p, ref)
        self.assertFalse(check['success'])
        self.assertEqual((check['missed'], check['extraCredits']), (1, 1))

    def test_missing_extra_unknown(self):
        p, ref = example()
        del p['rallies'][1]
        p['rallies'][2].update(t=None, winnerSide=None, credited=False)
        p['rallies'].insert(1, dict(p['rallies'][0], start=12, t=15, readyAt=17))
        check = compare(p, ref)
        self.assertFalse(check['success'])
        self.assertEqual((check['matched'], check['missed'], check['unresolved']), (6, 2, 1))
        self.assertEqual((check['extraCredits'], check['missingCredits']), (1, 2))

    def test_each_condition_required(self):
        for change in (dict(winnerSide=1), dict(displayPoints=['40','40']),
                       dict(games=[0,0]), dict(credited=False), dict(winnerSide=None)):
            p, ref = example()
            p['rallies'][-1].update(change)
            check = compare(p, ref)
            self.assertFalse(check['success'])
            self.assertEqual(check['longestCorrectRun'], 7)
            self.assertEqual(check['wrongWinner'], int(change.get('winnerSide') == 1))

    def test_partial_and_discontinuous_reference(self):
        for start, end in ((20,165), (0,145)):
            p, ref = example()
            p.update(start=start, end=end)
            p['rallies'] = [r for r in p['rallies'] if start <= r['start'] < end]
            self.assertFalse(compare(p, ref)['fullReferenceGame'])
        p, ref = example()
        ref[2]['score_before'] = '2:3 0:0'
        self.assertFalse(compare(p, ref)['success'])


if __name__ == '__main__':
    unittest.main()
