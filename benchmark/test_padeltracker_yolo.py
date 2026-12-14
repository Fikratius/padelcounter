import unittest

from padeltracker_yolo_audit import NAME, TRACK, summarize


class PadelComparisonTests(unittest.TestCase):
    def test_paired_decisions_and_abstention_backup(self):
        def row(y, t, status="positive"):
            return {"status": status, NAME: y, TRACK: t, "nearestTrainFrames": 3,
                    NAME + "_x": None if y is None else 100,
                    TRACK + "_x": None if t is None else 100}

        data = [row(10, 5), row(2, None), row(None, 3), row(30, 2),
                row(None, 45), row(None, 2, "unknown"), row(1, None, "missing")]
        result = summarize(data, [NAME, TRACK])
        self.assertEqual(result["pairedAt10"], dict(both=1, onlyPadel=1, onlyTrackNet=2, neither=1))
        fallback = next(x for x in result["fallbackAt10"] if x["first"] == NAME)
        # A wrong center from the primary model cannot be rescued by this rule.
        self.assertEqual(fallback["totalHits"], 3)
        self.assertEqual(fallback["extraWrong"], 1)
        self.assertEqual(fallback["extraUnknown"], 1)
        self.assertEqual(result["counts"]["positive"], 5)
