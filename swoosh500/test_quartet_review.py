"""The replay must keep team swaps, rejected awards and stray balls distinct."""

import unittest
from hashlib import sha256

from . import test_plai_transfer_audit as fixtures
from .plai_transfer_audit import audit
from .quartet_review import comparison, review_html


class Review(unittest.TestCase):
    def setUp(self):
        case = fixtures.AuditTest()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case = case

    def test_feed_and_miss_are_not_reclassified_as_winner(self):
        labels = [
            fixtures.point(5),
            {**fixtures.point(10), "kind": "feed", "side": None},
            fixtures.point(15),
            fixtures.point(20),
            fixtures.point(25, "low"),
        ]
        case = self.case
        pin = case.seal([5, 10, 20, 25, 30], labels, far=(20,))
        report = audit(case.run, case.review, pin)
        self.assertEqual(
            [r[1] for r in comparison(report, {"labels": labels})],
            ["correct", "feed", "miss", "wrong", "unknown", "extra"],
        )
        review = sha256(case.review.read_bytes()).hexdigest()
        page = review_html(case.run, case.review, pin, review, "<em>title</em>")
        self.assertIn("&lt;em&gt;title&lt;/em&gt;", page)
        self.assertIn("$('statusFilter').onchange", page)
        self.assertIn('id="replay"', page)
        self.assertEqual(page.count("<tr data-tag="), 6)
        with self.assertRaises(ValueError):
            review_html(case.run, case.review, pin, "0" * 64, "untrusted")

    def test_half_and_team_can_disagree(self):
        case = self.case
        labels = [dict(fixtures.point(5), team=1, nearTeam=1)]
        pin = case.seal([5], labels)
        report = audit(case.run, case.review, pin)
        self.assertEqual(report["awarded"]["correct"], 1)
        self.assertEqual(comparison(report, {"labels": labels}), [(5, "wrong", 1, 0)])

    def test_proposal_after_match_is_not_paid(self):
        case = self.case
        times = list(range(6, 301, 6))
        labels = [fixtures.point(t) for t in times]
        pin = case.seal(times, labels)
        report = audit(case.run, case.review, pin)
        rows = comparison(report, {"labels": labels})
        self.assertEqual(rows[-1], (300, "unawarded", "near", None))
        self.assertEqual(len(rows), 50)
