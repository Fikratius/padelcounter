"""Mechanics only. These fixtures are not evidence about any real match."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import plai_rig_eval as rig


def call(t, side='near'):
    return dict(t=t, availableAt=t+0.4, scoreEligible=False, side=side)


def point(t):
    return dict(t=t, kind='point', confidence='high', side='near')


class RigEvalTests(unittest.TestCase):
    def setUp(self):
        self.calls = [call(10*i) for i in range(1, 11)]
        self.window = dict(bounds=[0, 120], labels=[point(e['t']) for e in self.calls])

    def test_perfect_ten_inclusive_boundary_and_delay(self):
        self.calls[0] = call(8)
        self.calls[-1] = dict(call(102), availableAt=105)
        r = rig.assess(self.calls, self.window)
        self.assertTrue(r['tenConsecutive'])
        self.assertEqual(r['timedWinnerPrefix'], 10)
        self.assertEqual(r['maxDelaySeconds'], 3)
        self.assertEqual(r['medianDelaySeconds'], 0.4)

    def test_wrong_missing_unassigned_or_late_breaks_streak(self):
        for replacement in ([], [call(50, 'far')], [call(50, None)], [call(52.001)]):
            with self.subTest(replacement=replacement):
                r = rig.assess(self.calls[:4]+replacement+self.calls[5:], self.window)
                self.assertEqual(r['longestTimedRun'], 5)
                self.assertEqual(r['timedWinnerPrefix'], 4)
                self.assertFalse(r['tenConsecutive'])

    def test_entire_sequence_shift_fails_without_fitting_offset(self):
        r = rig.assess([call(e['t']+3) for e in self.calls], self.window)
        self.assertEqual(r['longestTimedRun'], 0)

    def test_extra_even_unassigned_breaks_continuity(self):
        for extra in (call(55), call(55, None)):
            r = rig.assess(self.calls[:5]+[extra]+self.calls[5:], self.window)
            self.assertEqual((r['correct'], r['longestTimedRun']), (10, 5))
        r = rig.assess([call(2)]+self.calls, self.window)
        self.assertEqual((r['timedWinnerPrefix'], r['longestTimedRun']), (0, 10))

    def test_ambiguous_duplicate_never_picks_correct_winner(self):
        r = rig.assess(self.calls[:4]+[call(49, 'far')]+self.calls[4:], self.window)
        self.assertEqual((r['timed'], r['longestTimedRun']), (9, 5))
        self.window['labels'].insert(5, dict(point(51), kind='feed', side=None))
        self.assertEqual(rig.assess(self.calls, self.window)['timed'], 9)

    def test_known_non_points_are_not_scorable_or_barriers(self):
        for kind in ('feed', 'first_fault', 'let'):
            w = self.window['labels'].copy()
            w.insert(5, dict(point(55), kind=kind, side=None))
            reference = dict(self.window, labels=w)
            self.assertTrue(rig.assess(self.calls, reference)['tenConsecutive'])
            extra = self.calls[:5]+[call(55)]+self.calls[5:]
            self.assertEqual(rig.assess(extra, reference)['longestTimedRun'], 5)

    def test_unknowns_break_reference_even_without_a_call(self):
        for kind in ('point', 'unclear', 'first_fault', 'feed'):
            w = self.window['labels'].copy()
            w.insert(5, dict(point(55), kind=kind, confidence='low', side=None))
            r = rig.assess(self.calls, dict(self.window, labels=w))
            self.assertEqual((r['referenceCeiling'], r['longestTimedRun']), (5, 5))
        self.window['labels'][4]['confidence'] = 'medium'
        self.assertFalse(rig.assess(self.calls, self.window, high_only=True)['tenConsecutive'])

    def test_clips_are_not_stitched(self):
        meta = dict(source='fixture', silentSourceSha256='fake', trainingUsed=False,
                    audioUsed=False, masked=True, events=self.window['labels'])
        intake = dict(source='fixture', videoSha256='fake', clips=[dict(start=0), dict(start=60)])
        windows = rig._review079(meta, intake)
        self.assertEqual([rig.assess(self.calls, w)['longestTimedRun'] for w in windows], [5, 5])

    def test_reject_invalid_forecast_or_reference(self):
        for change in (dict(t=True), dict(t=float('nan')), dict(availableAt=float('inf')),
                       dict(side='top'), dict(scoreEligible=True), dict(manual=True),
                       dict(availableAt=9), dict(availableAt=28)):
            with self.assertRaises(ValueError):
                rig.assess([dict(self.calls[0], **change)]+self.calls[1:], self.window)
        with self.assertRaises(ValueError):
            rig.assess(self.calls[::-1], self.window)
        with self.assertRaises(ValueError):
            rig.assess(self.calls, dict(self.window, bounds=[10, 100]))
        with self.assertRaises(ValueError):
            rig.assess(self.calls, dict(self.window, labels=self.window['labels'][::-1]))

    def test_seal_before_reference_and_reject_unpinned_review(self):
        with TemporaryDirectory() as temp:
            events = Path(temp)/'events'
            reference = Path(temp)/'reference'
            events.write_text(json.dumps(call(1))+'\n')
            digest = sha256(events.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'Digest'):
                rig.evaluate(events, '0'*64, reference)
            reference.write_text(json.dumps(dict(all=self.window)))
            with self.assertRaisesRegex(ValueError, 'Digest'):
                rig.evaluate(events, digest, reference)

    def test_graphic_requires_same_calls_in_all_paths(self):
        path = [(e['t']+2, 0) for e in self.calls] + [(112, 0)]
        for alternative in ((52, 1), (57, 0)):
            other = path.copy()
            other[4] = alternative
            d = rig._graphic_runs(self.calls+[call(110)], [path, other])
            self.assertEqual(d['nearTop']['commonLongestTimedRun'], 5)
            self.assertEqual(d['nearTop']['commonCorrect'], 9)
            self.assertEqual(d['nearBottom']['commonCorrect'], 0)
            self.assertFalse(d['certified'])
