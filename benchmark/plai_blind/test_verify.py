"""Contract tests only. No fixture is evidence about any real match."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmark.plai_blind.verify import score_progress, verify


def journal(teams):
    return [dict(t=(i + 1) * 4, team=team) for i, team in enumerate(teams)]


RULES = dict(format='golden', setsToWin=1)


class Scoring(unittest.TestCase):
    def test_two_sets_and_tiebreak(self):
        teams = [0] * 24 + ([0] * 4 + [1] * 4) * 6 + [1, 0] * 6 + [0, 0]
        result = score_progress(journal(teams), dict(format='advantage', setsToWin=2))
        self.assertEqual(result['setScores'], [[6, 0], [7, 6]])
        self.assertEqual(result['sets'], [2, 0])
        self.assertTrue(result['finished'])
        result = score_progress(journal(teams + [1]), dict(format='advantage', setsToWin=2))
        self.assertFalse(result['finished'])
        self.assertEqual(result['blockedBy']['reason'], 'after_match_end')

    def test_deuce_and_first_uncertainty(self):
        points = journal([1, 0] * 3 + [1, None, 1])
        g = score_progress(points, RULES)
        a = score_progress(points, dict(format='advantage', setsToWin=1))
        self.assertEqual(g['games'], [0, 1])
        self.assertEqual(a['games'], [0, 0])
        self.assertEqual(a['points'], ['40', 'AD'])
        self.assertEqual(a['pointCount'], 7)
        self.assertEqual(g['blockedBy'], dict(reason='abstention', index=7))


class Audit(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pred_path = Path(temp.name) / 'pred.json'
        self.ref_path = Path(temp.name) / 'ref.json'
        fields = dict(videoSha256='b' * 64, duration=120, rules=RULES, complete=True, synthetic=True,
                      zeroStart=True, teamMappingVerified=True, sourceIdentityVerified=True,
                      coordinateSystem='stable-team', clockId='original-seconds')
        coverage = dict(continuousCertified=True, duration=120, coveredSeconds=120,
                        uncoveredSeconds=0, gaps=[])
        self.pred = dict(**fields, schema='plai-blind-prediction-v1', realVideo=True,
                         heldOut=True, continuous=True, overlayMasked=True, manual=False,
                         scoreEligible=True, estimated=False, productionEligible=True, coverage=coverage,
                         referenceProvided=False, points=journal([0] * 24))
        self.ref = dict(**fields, schema='plai-blind-reference-v1', independent=True,
                        verified=True, points=journal([0] * 24))

    def check(self, tolerance=.75):
        self.pred_path.write_text(json.dumps(self.pred))
        self.ref_path.write_text(json.dumps(self.ref))
        digest = hashlib.sha256(self.pred_path.read_bytes()).hexdigest()
        return verify(self.pred_path, self.ref_path, digest, tolerance)

    def test_only_explicit_verified_declarations_can_pass(self):
        synthetic = self.check()
        self.assertEqual(synthetic['counts']['correct'], 24)
        self.assertFalse(synthetic['fullMatchPass'])
        self.assertFalse(synthetic['blindMatchExact'])
        # Exercise the input contract, not provenance. Files stay in the temp dir.
        self.pred['synthetic'] = self.ref['synthetic'] = False
        passed = self.check()
        self.assertTrue(passed['fullMatchPass'])
        self.assertFalse(passed['scoreCertified'])
        self.assertEqual(passed['correctScorePrefix'], 24)
        self.pred['estimated'] = True
        diagnostic = self.check()
        self.assertTrue(diagnostic['blindMatchExact'])
        self.assertFalse(diagnostic['fullMatchPass'])
        self.pred['estimated'] = False
        point = self.pred['points'][0]
        for name, value in (('estimated', True), ('scoreEligible', False),
                            ('productionEligible', False), ('source', 'video_estimate')):
            point[name] = value
            self.assertFalse(self.check()['fullMatchPass'])
            del point[name]
        for item, keys in ((self.pred, ('continuous', 'heldOut', 'overlayMasked', 'manual',
                                      'synthetic', 'realVideo', 'complete', 'scoreEligible',
                                      'estimated', 'productionEligible', 'referenceProvided')),
                           (self.ref, ('verified', 'synthetic', 'independent', 'complete'))):
            for name in (*keys, 'zeroStart', 'teamMappingVerified', 'sourceIdentityVerified', 'coordinateSystem'):
                original = item.pop(name)
                if name == 'complete':
                    item[name] = False
                with self.subTest(name=name):
                    self.assertFalse(self.check()['fullMatchPass'])
                item[name] = original

    def test_no_attested_coverage_or_clock_keeps_diagnostics_only(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        del self.pred['clockId'], self.ref['clockId'], self.pred['coverage']
        r = self.check()
        self.assertTrue(r['blindMatchExact'])
        self.assertEqual(r['counts']['correct'], 24)
        self.assertFalse(r['fullMatchPass'] or r['coverageCertified'])
        self.assertIn('clock_id_missing', r['blockers'])
        self.assertIn('prediction.coverage_not_certified', r['blockers'])

    def test_false_continuity_and_nonzero_source(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        for doc in (self.pred, self.ref):
            for key, value in (('sourceStart', 2), ('start', 4), ('cuts', [5]), ('review', True),
                               ('gaps', [12]), ('openTail', True), ('stale', True), ('blockedBy', 'unclear')):
                with self.subTest(doc=doc['schema'], key=key):
                    doc[key] = value
                    r = self.check()
                    self.assertFalse(r['blindMatchExact'] or r['fullMatchPass'])
                    self.assertIsNone(r['correctScorePrefix'])
                    del doc[key]
        original = self.pred['coverage']
        for update in (dict(duration=100), dict(coveredSeconds=119), dict(uncoveredSeconds=1),
                       dict(uncoveredSeconds=False), dict(gaps=[{'start': 0, 'end': 1}]),
                       dict(start=.125), dict(end=119), dict(continuousCertified=False)):
            with self.subTest(coverage=update):
                self.pred['coverage'] = dict(original, **update)
                r = self.check()
                self.assertFalse(r['coverageCertified'] or r['blindMatchExact'] or r['fullMatchPass'])

    def test_simulation_or_reference_exposure_never_passes(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        for doc in (self.pred, self.ref, self.pred['points'][2], self.ref['points'][3]):
            for field in ('simulation', 'simulated', 'synthetic'):
                with self.subTest(field=field):
                    original = doc.copy()
                    doc[field] = True
                    r = self.check()
                    self.assertFalse(r['blindMatchExact'] or r['fullMatchPass'])
                    doc.clear()
                    doc.update(original)
        for doc in (self.pred, self.pred['points'][1]):
            doc['referenceProvided'] = True
            r = self.check()
            self.assertFalse(r['blindMatchExact'] or r['fullMatchPass'])
            doc['referenceProvided'] = False
        self.pred['clockId'] = self.ref['clockId'] = 'simulation'
        self.assertFalse(self.check()['blindMatchExact'])

    def test_unverified_teams_only_match_by_time(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        self.pred['teamMappingVerified'] = False
        self.pred['points'][0]['team'] = 1
        self.pred['points'][1]['team'] = None
        r = self.check()
        self.assertFalse(r['winnerComparisonAvailable'] or r['fullMatchPass'])
        self.assertEqual(r['counts']['unmapped'], 23)
        self.assertEqual(r['counts']['abstained'], 1)
        self.assertEqual(r['counts']['correct'] + r['counts']['wrong'], 0)
        self.assertIsNone(r['correctScorePrefix'])
        self.assertIsNone(r['predictedScore'])
        self.assertEqual(r['rows'][0]['status'], 'unmapped')

    def test_unchanged_final_score_does_not_excuse_wrong_winners(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        self.pred['points'] = journal([0, 1] + [0] * 23)
        self.ref['points'] = journal([1] + [0] * 24)
        result = self.check()
        self.assertEqual(result['referenceScore'], result['predictedScore'])
        self.assertEqual(result['counts']['wrong'], 2)
        self.assertEqual(result['correctScorePrefix'], 0)
        self.assertFalse(result['fullMatchPass'])

    def test_nearest_time_wins_over_winner_identity(self):
        self.pred['points'][0].update(t=3.9, team=1)
        self.pred['points'].insert(1, dict(t=4.5, team=0))
        r = self.check()
        self.assertEqual(r['rows'][0]['status'], 'wrong')
        self.assertEqual(r['rows'][1]['status'], 'extra')

    def test_skips_misses_extra_points_and_no_restart(self):
        self.pred['points'][3]['team'] = None
        self.pred['points'][5]['team'] = 1
        del self.pred['points'][9]
        self.pred['points'].insert(11, dict(t=50, team=1))
        r = self.check()
        self.assertEqual(r['counts'], dict(correct=21, abstained=1, missed=1, wrong=1, unmapped=0,
                                          extra=1, unmatchedPredictions=1, predicted=24, reference=24))
        self.assertEqual(r['correctScorePrefix'], 3)
        self.assertEqual(r['firstMismatch']['t'], 16)
        self.assertEqual(r['predictedScore']['pointCount'], 3)
        self.assertEqual(r['rows'][-1]['status'], 'correct')
        self.assertFalse(r['fullMatchPass'])

    def test_partial_reference_has_no_final_score_or_extra_count(self):
        self.ref.update(complete=False, points=self.ref['points'][4:7])
        r = self.check()
        self.assertEqual(r['counts']['correct'], 3)
        self.assertEqual(r['counts']['unmatchedPredictions'], 21)
        for absent in (r['correctScorePrefix'], r['referenceScore'], r['counts']['extra']):
            self.assertIsNone(absent)
        self.assertFalse(r['fullMatchPass'])
        self.ref['verified'] = False
        self.assertEqual(self.check()['counts']['unmapped'], 3)

    def test_nonzero_or_unreviewed_reference_overrides_finish(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        for key in ('zeroStart', 'teamMappingVerified', 'sourceIdentityVerified'):
            self.ref[key] = False
            report = self.check()
            self.assertFalse(report['blindMatchExact'])
            self.assertIsNone(report['correctScorePrefix'])
            self.ref[key] = True
        self.ref['clockId'] = 'different-video-clock'
        with self.assertRaisesRegex(ValueError, 'clockId'):
            self.check()

    def test_illegal_or_incomplete_reference(self):
        self.pred['synthetic'] = self.ref['synthetic'] = False
        for n in (0, 23, 25):
            self.ref['points'] = self.pred['points'] = journal([0] * n)
            r = self.check()
            self.assertFalse(r['fullMatchPass'])
            self.assertFalse(r['referenceScore']['finished'])

    def test_check_digest_before_reading_reference(self):
        self.pred_path.write_text('untrusted bytes')
        with self.assertRaisesRegex(ValueError, 'forecast SHA'):
            verify(self.pred_path, self.ref_path, '0' * 64)
        self.assertFalse(self.ref_path.exists())

    def test_malformed_or_mismatched_journals(self):
        for doc in (self.pred, self.ref):
            t = doc['points'][2].pop('t')
            with self.assertRaises(ValueError):
                self.check()
            doc['points'][2]['t'] = t
        for update in (dict(team=False), dict(team=2), dict(t=float('nan')),
                       dict(t=-1), dict(t=4), dict(t=13), dict(t=121)):
            self.pred['points'] = journal([0] * 24)
            self.pred['points'][1].update(update)
            with self.assertRaises(ValueError):
                self.check()
        self.pred['points'] = journal([0] * 24)
        for name, value in (('videoSha256', 'a' * 64), ('duration', 121),
                            ('rules', dict(format='advantage', setsToWin=1))):
            original, self.ref[name] = self.ref[name], value
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                self.check()
            self.ref[name] = original
        for t in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.check(t)


if __name__ == '__main__':
    unittest.main()
