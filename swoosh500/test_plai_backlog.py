"""Offline planning and one-batch screening with temporary state and synthetic media."""
import hashlib
import json
import os
import time
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from swoosh500 import catalog, plai_backlog, plai_batch, plai_repeat, worker


def item(video, **changes):
    return dict(dict(id=f"-227334855_{video}", version="1700000000",
                     group_id=f"event-{video}", asset=f"src-{video}",
                     rights=dict(process=True, training=True), split="train",
                     sha256=catalog.uid(video)), **changes)


class BacklogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = worker.init(self.root)
        self.addCleanup(self.db.close)
        self.enterContext(patch("socket.socket", side_effect=AssertionError("offline")))

    def source(self, name, *rows):
        locator = catalog.PLAI if name == "main" else "https://vkvideo.ru/playlist/-227334855_1"
        sid = catalog.add_source(self.db, locator, name)
        with self.db:
            self.db.execute("INSERT INTO grants VALUES(?,1,1,0,'owner')", (sid,))
        catalog.ingest_page(self.db, sid, [dict(id=r["id"], version=r["version"]) for r in rows], "0")
        path = self.root / "manifests" / (name + ".json")
        path.write_text(json.dumps(dict(items=rows, assets={
            r["asset"]: dict(bytes=42, url="https://private.invalid/secret")
            for r in rows})))
        worker.sync_local(self.db, self.root)
        return path

    def plan(self, n=4):
        return plai_backlog.backlog(self.root, n)["queue"]

    def test_static_evidence(self):
        plan = plai_backlog.backlog()
        a = plan["archive"]
        self.assertEqual((a["seedCount"], a["screenedCount"], a["frameHashes"], a["pilotCount"],
                          a["unverifiedCount"]), (48, 10, 200, 2, 36))
        self.assertEqual(len(set(a["priority"]) | {r["id"] for r in a["recordings"]}), 48)
        self.assertEqual(plan["queue"]["status"], "offline")
        self.assertFalse(plan["hashVerified"])
        self.assertEqual(plai_backlog.backlog(self.root / "missing")["queue"]["status"], "unavailable")
        self.assertFalse((self.root / "missing").exists())
        with self.assertRaises(ValueError):
            self.plan(0)

    def test_priority_aliases_repeat_and_done(self):
        first, second = item(456239151), item(456242205, split="val")
        self.source("main", item(1), second, first, item(2, sha256=first["sha256"], group_id=first["group_id"]))
        self.source("album", first)
        plan = self.plan(2)
        self.assertEqual([len(x) for x in plan["batches"]], [2, 1])
        self.assertEqual([r["id"] for r in plan["batches"][0]], [first["id"], second["id"]])
        self.assertEqual(plan, self.plan(2))
        self.assertNotIn("secret", json.dumps(plan))
        with self.db:
            self.db.execute("UPDATE jobs SET state='done' WHERE id=?", (plan["batches"][0][0]["jobId"],))
        self.assertEqual(self.plan()["eligibleCount"], 2)

    def test_archive_and_conflicts(self):
        alias = catalog.uid("prior")
        self.source("main", item(456242234, sha256=alias), item(456241847), item(456242150),
                    item(30, sha256=alias), item(31, sha256=next(iter(plai_backlog.KNOWN.values()))),
                    item(32), item(33, group_id="plai-456242455"))
        self.source("album", item(32, version="1700000001", sha256=catalog.uid("changed")))
        self.assertEqual(self.plan()["eligibleCount"], 0)

    def test_live_authorization_and_split(self):
        path = self.source("main", item(1), item(2, live=True), item(3, split="test"),
                           item(4, group_id="unknown"), item(5, split="unassigned"),
                           item(6, rights=dict(process=True, training=False)), item(7, locked=True))
        self.assertEqual(self.plan()["eligibleCount"], 1)
        doc = json.loads(path.read_text())
        for change in [dict(live=True), dict(rights=dict(process=True, training=False)),
                       dict(group_id="other"), dict(sha256="0"*64)]:
            path.write_text(json.dumps(dict(doc, items=[item(1, **change)])))
            self.assertEqual(self.plan()["eligibleCount"], 0)
        path.unlink()
        self.assertEqual(self.plan()["eligibleCount"], 0)
        path.write_text(json.dumps(doc))
        self.assertEqual(self.plan()["eligibleCount"], 1)
        with self.db:
            self.db.execute("UPDATE grants SET training=0")
        self.assertEqual(self.plan()["eligibleCount"], 0)
        with self.db:
            self.db.execute("UPDATE grants SET training=1")
            self.db.execute("DELETE FROM match_split WHERE name='g:event-1'")
        self.assertEqual(self.plan()["eligibleCount"], 0)

    def batch_fixture(self, *ids):
        self.enterContext(patch.dict(os.environ, {"SWOOSH_CLOUD_WORKER": "1"}, clear=True))
        self.enterContext(patch.object(worker.platform, "system", return_value="Linux"))
        self.sync = self.enterContext(patch.object(worker.providers, "sync_vk"))
        data = {item(n)["id"]: str(n).encode().ljust(42) for n in ids}
        path = self.source("main", *(item(n, sha256=hashlib.sha256(body).hexdigest())
                                     for n, body in zip(ids, data.values())))

        def fetch(directory, source, rec, dest, size, *, guard):
            guard(force=True)
            self.assertEqual(size, 42)
            dest.write_bytes(data[rec["external_id"]])
            return 42

        self.fetch = self.enterContext(patch.object(worker.providers, "fetch", side_effect=fetch))
        self.enterContext(patch.object(worker, "_decoder_key", return_value="synthetic"))
        self.enterContext(patch.object(worker.screen, "screen_file", return_value={
            "metadata": {"duration_s": 5}, "intervals": []}))
        self.propose = self.enterContext(patch.object(worker.clips, "propose",
                                                   return_value=["private-task"]))
        self.permit = self.root / "quota.json"
        self.quota = dict(environment="cloud", max_charge_usd=0, overage_blocked=True,
                          evidence_id="test", free=sorted(worker.REQUIRED), expires=time.time()+900,
                          limit_bytes=420, limit_jobs=10)
        self.permit.write_text(json.dumps(self.quota))
        return path

    def test_one_batch_then_next_never_archived(self):
        old = [int(r["id"].split("_")[1]) for r in plai_backlog.archive()["recordings"]]
        self.batch_fixture(*old, 3, 1, 2)
        preview = plai_batch.run(self.root, 2)
        self.assertTrue(preview["readOnly"])
        self.assertEqual(preview["queue"]["eligibleCount"], 3)
        self.sync.assert_not_called()
        self.assertFalse((self.root / "plai-cycle.lock").exists())
        for ids in ([1, 2], [3], []):
            result = plai_batch.run(self.root, 2, execute=True)
            self.assertEqual([r["id"] for r in result["results"]], [item(n)["id"] for n in ids])
            self.assertEqual(result["completed"], len(ids))
            self.assertEqual(result["status"], "done" if ids else "idle")
            self.assertFalse(result["trainingPerformed"] or result["scoreEligible"])
            self.assertNotIn("private", json.dumps(result))
        self.assertEqual(self.fetch.call_count, 3)
        self.assertEqual(self.db.execute("SELECT count(*) FROM jobs WHERE attempts=0").fetchone()[0], 12)
        self.assertEqual(tuple(self.db.execute("SELECT jobs,actual_bytes FROM usage").fetchone()), (3, 126))

    def test_missing_permission_lock_and_quota(self):
        self.batch_fixture(1, 2)
        self.permit.unlink()
        self.assertEqual(plai_batch.run(self.root, execute=True)["status"], "waiting")
        self.permit.write_text(json.dumps(self.quota | dict(limit_jobs=1)))
        with plai_repeat.exclusive(self.root), self.assertRaises(BlockingIOError):
            plai_batch.run(self.root, execute=True)
        self.sync.assert_not_called()
        self.fetch.assert_not_called()
        with self.assertRaises(ValueError):
            plai_batch.run(self.root / "scratch", execute=True)
        self.assertFalse((self.root / "scratch/state.sqlite").exists())
        self.assertEqual(plai_batch.run(self.root, execute=True)["completed"], 1)
        self.assertEqual(plai_batch.run(self.root, execute=True)["reason"], "quota_exhausted")
        self.sync.assert_called_once()
        self.fetch.assert_called_once()

    def test_withdrawal_does_not_fill_slot(self):
        path = self.batch_fixture(1, 2, 3)
        def withdraw(*unused):
            doc = json.loads(path.read_text())
            doc["items"][1]["locked"] = True
            path.write_text(json.dumps(doc))
            return []
        self.propose.side_effect = withdraw
        result = plai_batch.run(self.root, 2, execute=True)
        self.assertEqual([r["status"] for r in result["results"]], ["done", "skipped"])
        self.fetch.assert_called_once()
        self.assertEqual(self.plan()["batches"][0][0]["id"], item(3)["id"])

    def test_claim_only_never_falls_back_or_cleans_another(self):
        self.source("main", item(1), item(2), item(3))
        a, b, _ = [r["jobId"] for r in self.plan()["batches"][0]]
        with self.db:
            self.db.execute("UPDATE jobs SET state='running',expires=0,attempts=3 WHERE id=?", (a,))
        self.assertIsNone(catalog.claim(self.db, only="missing"))
        self.assertIsNone(catalog.claim(self.db, only=b, skip=[b]))
        self.assertEqual(catalog.claim(self.db, only=b)["id"], b)
        self.assertIsNone(catalog.claim(self.db, only=b))
        self.assertEqual(self.db.execute("SELECT state FROM jobs WHERE id=?", (a,)).fetchone()[0],
                         "running")

    def test_oversized_job_does_not_block_small_job_in_same_batch(self):
        path = self.batch_fixture(1, 2, 3)
        doc = json.loads(path.read_text())
        doc["assets"][item(1)["asset"]]["bytes"] = self.quota["limit_bytes"] + 1
        path.write_text(json.dumps(doc))
        result = plai_batch.run(self.root, 2, execute=True)
        self.assertEqual([r["status"] for r in result["results"]], ["waiting", "done"])
        self.assertEqual(result["results"][1]["id"], item(2)["id"])
        self.fetch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
