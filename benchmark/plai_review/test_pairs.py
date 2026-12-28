import unittest

from . import pairs, journal


def calls(*winners):
    return [dict(seq=i+1, t=10*i+1., availableAt=10*i+3.5, pair=w, scoreEligible=False)
            for i, w in enumerate(winners)]


class TestPairReview(unittest.TestCase):
    def test_complete_and_correct_under_one_mapping_only(self):
        data = pairs._report(calls(0, 1, 1), [[(3., 0), (13., 1), (23., 1)]])
        results = data['allPathRanges']
        self.assertEqual(results['blackWhiteTop']['exactSequence'], [1, 1])
        self.assertEqual(results['greenBlueTop']['exactSequence'], [0, 0])
        self.assertEqual(results['blackWhiteTop']['timedWinnerPrefix'], [3, 3])

    def test_later_agreement_does_not_repair_prefix(self):
        events = calls(0, 1, 1)
        paths = [[(3., 0), (13., 1), (23., 1)], [(3., 0), (13., 0), (23., 1)]]
        report = pairs._report(events, paths)['allPathRanges']['blackWhiteTop']
        self.assertEqual(report['winnerPrefix'], [1, 3])
        self.assertEqual(report['ordinalCorrect'], [2, 3])
        self.assertEqual(report['exactSequence'], [0, 1])
        bad = pairs._report(events[0:2], paths)['allPathRanges']['blackWhiteTop']
        self.assertEqual(bad['missing'], [1, 1])
        self.assertEqual(bad['exactSequence'], [0, 0])

    def test_ambiguous_path_agrees_with_journal(self):
        state = ((0, 0), (0, 0), ('0', '0'))
        samples = [journal.ZERO]
        for team in [0]*24+([0]*4+[1]*4)*6+[0]*6:
            state = journal.point.advance(state, team, golden=True)
            samples.append(((6, 0) if state[0][0] else (), state[1], state[2]))
        samples[2:2] = [samples[0], samples[1]]
        frames = [s for s in samples for _ in range(4)]+[None]*10
        aggregate, paths = pairs._alternatives(frames, True)
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(paths[0]), 79)
        self.assertFalse(aggregate['complete'] or aggregate['scoreEligible'])
        with self.assertRaises(ValueError):
            pairs._alternatives(frames, False)

    def test_reject_invalid_evidence(self):
        for field, value in [('seq', 2), ('pair', True), ('scoreEligible', True),
                             ('t', float('nan')), ('availableAt', 0)]:
            with self.assertRaises(ValueError):
                pairs._validate([{**calls(0)[0], field:value}])
