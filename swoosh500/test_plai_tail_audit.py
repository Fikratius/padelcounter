"""Synthetic, independently timed point and nonpoint reviews."""

import unittest

from .plai_rig_exchange import Bearing
from .plai_tail_audit import breakdown
from .test_plai_rig_exchange import tape


def call(t, side):
    return {"t": t, "availableAt": t + 1, "side": side, "scoreEligible": False}


def point(t):
    return {"t": t, "side": "far", "kind": "point", "confidence": "high"}


class AuditTests(unittest.TestCase):
    def test_tracking_support_is_not_an_award(self):
        rows = [
            Bearing(2.95, 1, 0, 5, depth=4, height=1.1),
            Bearing(7.95, 1, 0, 0),
            Bearing(13.1, -1, 0, 5),
        ]
        review = {
            "bounds": [0, 22],
            "labels": [
                point(0.2),
                point(3),
                point(8),
                point(13),
                dict(point(19), kind="feed", side=None),
            ],
        }
        d = breakdown(
            tape(rows, through=22),
            [call(8, "near"), call(13, "far"), call(19, "near")],
            review,
        )
        self.assertEqual(d["nonPoints"]["feed"], {"reviewed": 1, "called": 1})
        self.assertEqual(d["score"]["correct"], 1)
        self.assertEqual(
            d["lastHalfSecond"]["missed"],
            {"points": 2, "incompleteWindow": 1, "withStereo": 1},
        )
        self.assertEqual(d["lastHalfSecond"]["wrong"]["bearingOnly"], 1)
        self.assertEqual(d["lastHalfSecond"]["correct"]["noBearing"], 1)

    def test_ambiguous_pair_never_counts_as_resolved(self):
        d = breakdown(
            tape([]),
            [call(2, "far")],
            {"bounds": [0, 8], "labels": [point(1), point(3)]},
        )
        self.assertEqual(d["lastHalfSecond"]["missed"]["noBearing"], 2)
        self.assertEqual(d["score"]["longestTimedRun"], 0)
