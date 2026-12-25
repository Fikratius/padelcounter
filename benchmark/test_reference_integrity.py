"""Run from repository root with python3 benchmark/test_reference_integrity.py."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('reference_integrity', Path(__file__).with_name('reference-integrity.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReferenceChecks(unittest.TestCase):
    def setUp(self):
        self.rows = audit.table(audit.REFERENCE / 'score_events.csv')
        self.changes = audit.table(audit.REFERENCE / 'score_corrections.csv')

    def test_actual_events(self):
        report = audit.pari()
        self.assertEqual(report['sets'], ['4:6', '6:2', '1:6'])
        self.assertEqual([b['between'] for b in report['breaks']], [[26, 27], [69, 70]])
        self.assertTrue(all(b['documented'] for b in report['breaks']))
        self.assertEqual(report['continuousGames'], 23)
        self.assertEqual(report['continuousGameRecords'], 148)
        self.assertEqual(report['excludedEvents'], [[19, 27], [65, 72]])
        self.assertTrue(report['developmentReplay']['eventIDsAgree'])
        self.assertFalse(report['developmentReplay']['contactTimingVerified'])

    def test_missing_corrections_do_not_repair_history(self):
        raw = audit.audit_events(self.rows, [])
        self.assertEqual(raw['continuousGames'], 23)
        self.assertFalse(any(b['documented'] for b in raw['breaks']))
        self.changes[0]['previous_state'] = '0:0 0:0'
        with self.assertRaises(ValueError):
            audit.audit_events(self.rows, self.changes)

    def test_invalid_indices_clock_winner_or_incomplete_set(self):
        for changes in ({'event': '42'}, {'time_seconds': 'nan'},
                        {'winner_team': 'top'}, {'time_seconds': '405'}):
            rows = self.rows.copy()
            rows[1] = dict(rows[1], **changes)
            with self.assertRaises(ValueError):
                audit.audit_events(rows, self.changes)
        with self.assertRaises(ValueError):
            audit.audit_events(self.rows[:-1], self.changes)

    def test_advantage(self):
        self.assertEqual(audit.advance('1:1 40:40', 1), '1:1 40:AD')
        self.assertEqual(audit.advance('1:1 40:AD', 0), '1:1 40:40')
        self.assertEqual(audit.advance('1:1 AD:40', 0), '2:1 0:0')

    def test_ocr(self):
        events = audit.load(audit.PLAI / 'scoreboard-full/ledger.json')['events']
        self.assertEqual(audit.ocr_errors(events), [])
        events[1]['winner_team'] = 0
        self.assertEqual(audit.ocr_errors(events), [2])

    def test_snapshot(self):
        report = audit.report()
        self.assertEqual(report, audit.load(audit.BENCH / 'reference-integrity.json'))
        self.assertFalse(report['refereeInputAllowed'])
        self.assertFalse(report['scoreCertified'])
        self.assertTrue(report['barcelona']['pointJournalAbsent'])
        self.assertTrue(report['padelvic']['duplicateSideList'])
        for name in ('dense', 'ten', 'full'):
            variant = report['plai']['variants'][name]
            self.assertTrue(variant['sameEventsAsFull'])
            self.assertFalse(variant['verified'])


if __name__ == '__main__':
    unittest.main()
