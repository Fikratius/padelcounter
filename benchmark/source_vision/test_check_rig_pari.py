"""Post-inference controls. No predictor output is used as a scoring oracle."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check_rig_pari import check_files, compare


def fixture():
    # A mixed game. The visitors win four of five points.
    states = ["1:2 0:0", "1:2 0:15", "1:2 15:15", "1:2 15:30", "1:2 15:40", "1:3 0:0"]
    refs, rallies, points = [], [], []
    for i, (before, after) in enumerate(zip(states, states[1:])):
        t = 20 * i + 10
        side = -1 if i == 1 else 1
        refs.append(dict(event=i+1, set=1, score_before=before, score_after=after,
                         time_seconds=t+3, winner_team="top" if i == 1 else "bottom"))
        rallies.append(dict(start=t-6, t=t, readyAt=t+2, reason="bounce", credited=True,
                            winnerSide=side, displayPoints=after.split()[1].split(":"),
                            games=[0, int(i == 4)]))
        points.append(dict(t=t, winnerSide=side, readyAt=t+2, team=int(i != 1)))
    board = dict(pointResults=points, pointCount=5, games=[0, 1], displayPoints=["0", "0"])
    return dict(start=0, end=100, nearTeam=0, rallies=rallies, estimatedScore=board), refs


class RigCheck(unittest.TestCase):
    def test_exact_game(self):
        prediction, reference = fixture()
        report = compare(prediction, reference)
        self.assertTrue(report["success"])
        self.assertTrue(report["completeBeforeNextServeOrEnd"])
        self.assertTrue(report["engineJournalMatches"])
        self.assertEqual(report["correctStates"], 5)
        self.assertEqual(report["winnerLabelBaseline"],
                         dict(alwaysNearCorrect=1, alwaysFarCorrect=4, bothSidesWonPoints=True))
        self.assertEqual([r["winner"] for r in report["rows"][:2]], ["bottom", "top"])

    def test_score_state_and_credit_are_both_required(self):
        for change in (dict(winnerSide=-1), dict(displayPoints=["0", "30"]), dict(games=[0, 1]),
                       dict(credited=False), dict(t=None, winnerSide=None, credited=False)):
            p, ref = fixture()
            p["rallies"][0].update(change)
            self.assertFalse(compare(p, ref)["success"])
        p, ref = fixture()
        p["estimatedScore"]["pointResults"][2]["team"] = 0
        report = compare(p, ref)
        self.assertTrue(report["scoreSequenceMatches"])
        self.assertFalse(report["engineJournalMatches"])
        self.assertFalse(report["success"])

    def test_missing_extra_and_trimmed(self):
        p, ref = fixture()
        del p["rallies"][0]
        self.assertEqual(compare(p, ref)["missed"], 1)
        p["start"] = 20
        self.assertFalse(compare(p, ref)["fullReferenceGame"])
        p, ref = fixture()
        p["rallies"].insert(1, dict(p["rallies"][0], start=15, t=18, readyAt=20))
        self.assertEqual(compare(p, ref)["extraCredits"], 1)
        self.assertFalse(compare(p, ref)["success"])

    def test_no_batch_or_out_of_order_awards(self):
        for ready in (32, 34, 101):
            p, ref = fixture()
            del p["estimatedScore"]
            p["rallies"][0]["readyAt"] = ready
            result = compare(p, ref)
            self.assertTrue(result["scoreSequenceMatches"])
            self.assertFalse(result["creditClockValid"])
            self.assertFalse(result["success"])
        p, ref = fixture()
        del p["estimatedScore"]
        p["rallies"][0]["readyAt"] = 25
        self.assertFalse(compare(p, ref)["completeBeforeNextServeOrEnd"])

    def test_lag_and_side_map(self):
        p, ref = fixture()
        ref[-1]["time_seconds"] = 89.99
        self.assertFalse(compare(p, ref)["success"])
        ref[0]["time_seconds"] = 20.01
        self.assertEqual(compare(p, ref)["extraCredits"], 2)
        with self.assertRaises(ValueError):
            compare(dict(start=3740, end=3850, nearTeam=1, rallies=[]), [])
        with self.assertRaises(ValueError):
            compare(dict(p, schema="end-court-game-v1"), ref)
        for changes in (dict(t=3), dict(readyAt=1), dict(winnerSide=True), dict(games=[False, 0])):
            p, ref = fixture()
            p["rallies"][0].update(changes)
            with self.assertRaises(ValueError):
                compare(p, ref)

    def test_files_are_hashed_and_reference_is_pinned(self):
        with tempfile.TemporaryDirectory() as work:
            p, ref = fixture()
            pred = Path(work) / "p.json"
            ledger = Path(work) / "ref.csv"
            pred.write_text(json.dumps(p))
            keys = list(ref[0])
            ledger.write_text(",".join(keys) + "\n" +
                              "".join(",".join(str(r[k]) for k in keys) + "\n" for r in ref))
            digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
            with patch("check_rig_pari.LEDGER_SHA256", digest):
                report = check_files(pred, ledger)
                self.assertTrue(report["success"])
                self.assertEqual(report["predictionSha256"], hashlib.sha256(pred.read_bytes()).hexdigest())
                self.assertEqual(report["referenceSha256"], digest)
                ledger.write_text(ledger.read_text() + "\n")
                with self.assertRaises(ValueError):
                    check_files(pred, ledger)


if __name__ == "__main__":
    unittest.main()
