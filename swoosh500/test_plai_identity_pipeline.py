"""The transfer audit must reproduce ray cleanup before opening a review."""

import json
import unittest

from . import test_plai_transfer_audit as fixture
from .plai_ray_identity import clean
from .plai_rig_judge import write
from .plai_transfer_audit import audit
from .swoosh import sha
from .test_plai_ray_conflict import packet
from .test_plai_ray_identity import HEADER


class IdentityPipelineTest(unittest.TestCase):
    def setUp(self):
        replay = fixture.AuditTest()
        replay.setUp()
        self.addCleanup(replay.doCleanups)
        self.pin = replay.seal([5], [fixture.point(5)])
        self.root = replay.run
        self.review = replay.review
        self.summary = self.root / "summary.json"
        self.meta = json.loads(self.summary.read_bytes())
        self.raw = self.root / "optical-raw.jsonl"
        self.filtered = self.root / "optical.jsonl"
        self.changes = self.root / "ray-identity.jsonl"

    def publish(self, changed=True):
        rows = [HEADER, packet(0, 7.5), packet(1 / 30, 8)]
        if changed:
            rows.append(packet(2 / 30, -7, mono=True))
        original = write(self.raw, rows)
        info = clean(self.raw, self.filtered)
        info["rawSha256"] = original
        info["auditSha256"] = write(self.changes, info.pop("audit"))
        self.meta.update(
            inputs={"optical.jsonl": original},
            opticalSha256=sha(self.filtered),
            rayIdentity=info,
        )
        if not changed:
            self.raw.unlink()
        return info

    def check(self):
        self.summary.write_text(json.dumps(self.meta))
        return audit(self.root, self.review, self.pin)["timed"]["correct"]

    def test_legacy_and_unchanged_without_duplicate_raw(self):
        self.assertEqual(self.check(), 1)
        self.publish(changed=False)
        self.assertFalse(self.raw.exists())
        self.assertEqual(self.check(), 1)
        self.meta["inputs"] = {"C1.mp4": "0" * 64}
        self.assertEqual(self.check(), 1)

    def test_original_receipt_and_complete_journals_required(self):
        info = self.publish()
        self.assertEqual(info["removedObservations"], 1)
        self.assertEqual(self.check(), 1)
        for path in (self.filtered, self.raw, self.changes):
            with self.subTest(path=path):
                data = path.read_bytes()
                path.unlink()
                with self.assertRaises(ValueError):
                    self.check()
                path.write_bytes(data + b"\n")
                with self.assertRaises(ValueError):
                    self.check()
                path.write_bytes(data)
        self.meta["inputs"]["optical.jsonl"] = self.meta["opticalSha256"]
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.check()
        del self.meta["rayIdentity"]
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.check()

    def test_rehashed_fake_exclusion_rejected_before_reading_review(self):
        info = self.publish()
        self.review.unlink()
        row = json.loads(self.changes.read_bytes())
        row["removedIds"] = ["unrelated-observation"]
        self.changes.unlink()
        info["auditSha256"] = write(self.changes, [row])
        with self.assertRaisesRegex(ValueError, "identity replay"):
            self.check()

    def test_rehashed_optical_tampering_and_summary_changes(self):
        info = self.publish()
        for key, value in (("removedRows", 0), ("scoreEligible", 0), ("frames", 5)):
            with self.subTest(field=key):
                self.meta["rayIdentity"] = dict(info, **{key: value})
                with self.assertRaisesRegex(ValueError, "identity replay"):
                    self.check()
        self.meta["rayIdentity"] = info
        self.filtered.write_bytes(self.raw.read_bytes())
        self.meta["opticalSha256"] = sha(self.filtered)
        with self.assertRaisesRegex(ValueError, "identity replay"):
            self.check()
