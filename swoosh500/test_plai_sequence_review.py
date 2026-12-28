import unittest

from swoosh500.plai_sequence_review import sequence


def item(t, side='far', kind='point', confidence='high'):
    return dict(t=t, side=side, kind=kind, confidence=confidence)


class SequenceTest(unittest.TestCase):
    def test_unresolved_does_not_extend_a_streak(self):
        rows = [item(2), item(6, None, 'unclear', 'low'), item(12), item(20)]
        report = sequence(rows, [item(t) for t in (2, 6, 12, 20)])
        self.assertEqual(report['timedWinnerPrefix'], 1)
        self.assertEqual(report['longestTimedRun'], 2)
        self.assertFalse(report['fullSequence'])
        self.assertEqual(report['other']['callsOnUnresolved'], 1)

    def test_extra_point_on_repeat_and_spare(self):
        rows = [item(1), item(7, None, 'first_fault'), item(12), item(21, None, 'feed')]
        result = sequence(rows, [item(1), item(7), item(12), item(21)])
        self.assertEqual(result['timedWinnerPrefix'], 1)
        self.assertEqual(result['longestTimedRun'], 1)
        self.assertEqual(result['other']['callsOn_feed'], 1)
        self.assertEqual(result['other']['callsOn_first_fault'], 1)
        self.assertTrue(sequence(rows, [item(1), item(12)])['fullSequence'])
        self.assertFalse(sequence(rows, [item(1), item(12), item(21)])['fullSequence'])

    def test_wrong_missed_and_late(self):
        rows = [item(1), item(8), item(16)]
        for calls in ([item(1), item(8, 'near'), item(16)], [item(1), item(16)],
                      [item(1), item(11), item(16)]):
            r = sequence(rows, calls)
            self.assertEqual(r['timedWinnerPrefix'], 1)
            self.assertFalse(r['fullSequence'])
        self.assertFalse(sequence([], [])['fullSequence'])
        with self.assertRaises(ValueError):
            sequence([item(2), item(2)], [])
