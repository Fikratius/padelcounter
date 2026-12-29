"""Offline diagnostic fixtures with no camera footage or visual labels."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .plai_transfer_audit import audit
from .swoosh import scoreboard


def point(t: float, confidence: str = "high") -> dict:
    return {"t": t, "side": "near", "kind": "point", "confidence": confidence}


class AuditTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.review = self.run / "review.json"

    def journal(self, name: str, rows: list[dict]) -> str:
        data = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
        (self.run / f"{name}.jsonl").write_bytes(data)
        return sha256(data).hexdigest()

    def seal(self, times, labels, rejected=(), far=()) -> str:
        calls = [
            {
                "t": t,
                "availableAt": t + 1,
                "side": "far" if t in far else "near",
                "scoreEligible": False,
            }
            for t in times
        ]
        scores, last = scoreboard(calls, False)
        phases = [{"phase": "point", "at": e["availableAt"]} for e in calls]
        meta = {
            "schema": "swoosh-quartet-v1",
            "simulated": True,
            "scoreEligible": False,
            "scoreCertified": False,
            "audioUsed": False,
            "initialScore": "assumed_zero",
            "changeEnds": False,
            "start": 0,
            "end": 600,
            "events": len(calls),
            "lastScore": last,
            "unawarded": sum(not s["awarded"] for s in scores),
            "forecastSha256": self.journal("events", calls),
            "scoreSha256": self.journal("score", scores),
            "phaseSha256": self.journal("phases", phases),
            "excludedSha256": self.journal("excluded", rejected),
        }
        (self.run / "summary.json").write_text(json.dumps(meta))
        self.review.write_text(
            json.dumps({"all": {"bounds": [0, 600], "labels": labels}})
        )
        return meta["forecastSha256"]

    def test_optional_range_journal_never_credits_points(self):
        pin = self.seal([22], [point(22), point(44)])
        path = self.run / "summary.json"
        meta = json.loads(path.read_text())
        info = {
            "schema": "causal-depth-v1",
            "sha256": self.journal("depth", [{"method": "crossing", "t": 44}]),
            "methods": {"crossing": 1},
            "estimates": 1,
            "scoreEligible": False,
        }
        with self.assertRaises(ValueError):
            audit(self.run, self.review, pin)
        meta["temporalDepth"] = info
        path.write_text(json.dumps(meta))
        self.assertEqual(audit(self.run, self.review, pin)["awarded"]["correct"], 1)
        for update in [{"scoreEligible": True}, {"estimates": 2}, {"sha256": "0" * 64}]:
            meta["temporalDepth"] = dict(info, **update)
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                audit(self.run, self.review, pin)

    def test_calls_after_finish_are_not_credited(self):
        times = list(range(6, 301, 6))
        pin = self.seal(times, [point(t + 0.5) for t in times])
        data = audit(self.run, self.review, pin)
        for field, n in [("timed", 50), ("awarded", 48)]:
            report = data[field]
            self.assertEqual(report["correct"], n)
            self.assertEqual(report["accuracy"], n / 50)
            self.assertEqual(report["timedWinnerPrefix"], n)
            self.assertEqual(report["longestTimedRun"], n)
        self.assertEqual(data["awarded"]["stages"]["unawarded"], 2)
        self.assertEqual(data["finishedAt"], 289)
        self.assertEqual(data["firstUnawarded"]["t"], 294)
        self.assertEqual(data["firstKnownAfterFinish"], 294.5)
        self.assertEqual(data["knownAfterFinish"], 2)
        self.assertIsNone(data["rows"][-1]["award"])

    def test_awarded_only_rechecks_uniqueness(self):
        times = list(range(6, 289, 6))
        pin = self.seal([*times, 291], [point(t) for t in times[:-1]] + [point(289)])
        data = audit(self.run, self.review, pin)
        self.assertEqual(data["rows"][-1]["stage"], "ambiguous")
        self.assertEqual(data["rows"][-1]["awardedStage"], "correct")
        self.assertEqual(data["awarded"]["longestTimedRun"], 48)
        self.assertEqual(data["timed"]["longestTimedRun"], 47)
        self.assertIsNone(data["firstKnownAfterFinish"])

    def test_rejections_ties_and_wrong_sides(self):
        labels = [point(t) for t in [5, 10, 19, 21, 26, 32]] + [
            point(35, "low"),
            point(40),
            point(46),
        ]
        pin = self.seal(
            [5, 10, 20, 40, 46], labels, [{"t": 24, "reason": "handling"}], far=[10]
        )
        data = audit(
            self.run, self.review, pin, sha256(self.review.read_bytes()).hexdigest()
        )
        self.assertEqual(data["timed"], data["awarded"])
        report = data["timed"]
        self.assertEqual(
            report["stages"],
            {
                "noProposal": 1,
                "nearbyRejected": 1,
                "ambiguous": 2,
                "wrong": 1,
                "correct": 3,
            },
        )
        self.assertEqual(report["timedWinnerPrefix"], 1)
        self.assertEqual(report["longestTimedRun"], 2)
        self.assertEqual(report["accuracy"], 3 / 8)
        self.assertEqual(data["rows"][4]["rejected"][0]["reason"], "handling")
        self.assertIsNone(data["firstUnawarded"])
        self.assertIsNone(data["finishedAt"])

    def test_extra_calls_and_unresolved_labels_break_streaks(self):
        pin = self.seal(
            [5, 10, 15, 25], [point(5), point(15), point(20, "low"), point(25)]
        )
        data = audit(self.run, self.review, pin)
        report = data["awarded"]
        self.assertEqual([q["t"] for q in data["unmatchedCalls"]], [10])
        self.assertEqual(report["timedWinnerPrefix"], 1)
        self.assertEqual(report["longestTimedRun"], 1)
        self.assertEqual(report["correct"], 3)
        self.assertEqual(report["callsWithoutUniqueKnownPoint"], 1)
        pin = self.seal([], [])
        self.assertIsNone(audit(self.run, self.review, pin)["timed"]["accuracy"])

    def test_digests_before_review(self):
        pin = self.seal([5], [point(5)])
        with self.assertRaisesRegex(ValueError, "Digest"):
            audit(self.run, self.review, pin, "0" * 64)
        self.review.unlink()
        for name in ("events", "phases", "score", "excluded"):
            path = self.run / f"{name}.jsonl"
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Digest"):
                audit(self.run, self.review, pin)
            path.write_bytes(original)

    def test_rehashed_score_must_match_replay(self):
        pin = self.seal([5], [point(5)])
        path = self.run / "summary.json"
        meta = json.loads(path.read_bytes())
        meta["scoreSha256"] = self.journal("score", [])
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Score journal"):
            audit(self.run, self.review, pin)
