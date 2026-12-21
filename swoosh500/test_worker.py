"""Offline worker integration. All HTTP responses, platform and media analysis are synthetic."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from swoosh500 import catalog, clips, matches, providers, screen, worker


DATA = b"synthetic-worker-input"


class Response(io.BytesIO):
    def getheader(self, name):
        return str(len(DATA)) if name == "Content-Length" else None


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"SWOOSH_CLOUD_WORKER": "1",
                                                 "SWOOSH_MEDIA_HOSTS": "media.invalid"}, clear=True))
        self.system = self.enterContext(patch.object(worker.platform, "system", return_value="Linux"))
        self.http = self.enterContext(patch.object(providers, "_request",
                                                  side_effect=lambda *a, **k: Response(DATA)))
        self.scan = self.enterContext(patch.object(screen, "screen_file", return_value={
            "metadata": {"duration_s": 12, "sampled_seconds": 12},
            "intervals": [dict(start=0, end=12, kind="rally")]}))
        self.propose = self.enterContext(patch.object(clips, "propose", return_value=["private-clip"]))
        self.open_db()
        catalog.add_source(self.db, "manifest:owner")
        self.item = dict(id="fixture", version="1", duration=12, asset="sample", split="train",
                         sha256=hashlib.sha256(DATA).hexdigest(),
                         rights=dict(process=True, training=False, public=False))
        self.export(self.item)
        self.quota()

    def open_db(self):
        self.db = worker.init(self.root)
        self.addCleanup(self.db.close)

    def export(self, *items):
        asset = dict(bytes=len(DATA), url="https://media.invalid/original?sig=privateToken")
        (self.root/"manifests"/"owner.json").write_text(json.dumps(dict(items=items, assets={"sample":asset})))

    def quota(self, **overrides):
        policy = dict(environment="cloud", max_charge_usd=0, overage_blocked=True,
                      evidence_id="test-only", free=sorted(worker.REQUIRED), expires=time.time()+1800,
                      limit_bytes=10*len(DATA), limit_jobs=10)
        (self.root/"quota.json").write_text(json.dumps(dict(policy, **overrides)))

    def tick(self, **options):
        return worker.tick(self.db, self.root, **options)

    def one(self, sql):
        return self.db.execute(sql).fetchone()

    def test_unverified_or_local_blocks_before_sync_and_claim(self):
        worker.sync(self.db, self.root)
        with patch.object(worker, "sync") as sync:
            (self.root/"quota.json").unlink()
            self.assertEqual(self.tick()["reason"], "free_quota_unverified")
            for invalid in [dict(expires=time.time()-1), dict(expires=time.time()+2*worker.DAY),
                            dict(max_charge_usd=1), dict(max_charge_usd=False),
                            dict(free=["compute"]), dict(limit_bytes=True),
                            dict(overage_blocked=False), dict(limit_jobs=0), dict(evidence_id="")]:
                with self.subTest(invalid=invalid):
                    self.quota(**invalid)
                    self.assertEqual(self.tick()["reason"], "free_quota_unverified")
            self.quota()
            self.system.return_value = "Darwin"
            self.assertEqual(self.tick()["reason"], "cloud_worker_only")
            self.system.return_value = "Linux"
            os.environ.pop("SWOOSH_CLOUD_WORKER")
            self.assertEqual(self.tick()["reason"], "cloud_worker_only")
            sync.assert_not_called()
        self.assertEqual(tuple(self.one("SELECT state,attempts FROM jobs")), ("queued",0))
        self.assertIsNone(self.one("SELECT * FROM usage"))
        self.http.assert_not_called()
        self.scan.assert_not_called()

    def test_crash_after_screen_lease_recovery_and_resync(self):
        self.propose.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.tick()
        job = dict(self.one("SELECT * FROM jobs"))
        self.assertEqual(job["state"], "running")
        self.assertEqual(self.one("SELECT stage FROM stages")[0], "screen")
        self.assertEqual(self.one("SELECT cache_key FROM stages")[0], job["checkpoint"])
        self.db.close()
        self.open_db()
        self.propose.side_effect = None
        self.assertEqual(self.tick()["status"], "idle")
        with self.db:
            self.db.execute("UPDATE jobs SET expires=0")
        result = self.tick()
        self.assertEqual(result, dict(status="done",cache_hit=True,tasks=["private-clip"]))
        self.scan.assert_called_once()
        with self.assertRaisesRegex(ValueError, "lease lost"):
            catalog.checkpoint(self.db, job, "screen", "stale", {}, done=True)
        self.assertEqual(self.tick()["status"], "idle")
        self.assertEqual(self.http.call_count, 2)
        self.assertEqual(tuple(self.one("SELECT count(*),state,attempts FROM jobs")), (1,"done",2))
        self.assertEqual(tuple(self.one("SELECT count(*),cache_hit,seconds_sampled FROM receipts")),
                         (1,1,12))
        self.assertEqual(self.one("SELECT count(*) FROM stages")[0], 2)
        self.assertEqual(matches.report(self.db)["audit"]["categories"]["rally"]["population"], 1)
        self.assertEqual(list((self.root/"scratch").iterdir()), [])
        self.assertNotIn("privateToken", "".join(self.db.iterdump()))

    def test_same_content_reuses_screen_but_new_version_rescreens(self):
        self.export(self.item, dict(self.item,id="alias"), dict(self.item,version="2"))
        self.assertEqual([self.tick()["cache_hit"] for _ in range(3)], [False,True,False])
        self.assertEqual(self.scan.call_count, 2)
        self.assertEqual(self.one("SELECT count(*) FROM receipts")[0], 3)
        self.assertEqual(self.tick()["status"], "idle")

    def test_insufficient_bytes_wait_without_spending_retries(self):
        self.quota(limit_bytes=len(DATA)-1)
        for _ in range(4):
            self.assertEqual(self.tick()["reason"], "quota_exhausted")
        self.assertEqual(tuple(self.one("SELECT state,attempts,lease FROM jobs")), ("waiting",0,None))
        self.http.assert_not_called()
        self.quota(limit_bytes=len(DATA))
        self.assertEqual(self.tick()["status"], "done")
        self.assertEqual(tuple(self.one("SELECT jobs,reserved_bytes,actual_bytes FROM usage")),
                         (1,len(DATA),len(DATA)))

    def test_daily_cap_prevents_further_sync_and_preserves_queue(self):
        self.export(self.item, dict(self.item,id="next"))
        self.quota(limit_jobs=1)
        self.assertEqual(self.tick()["status"], "done")
        with patch.object(worker, "sync") as sync:
            self.assertEqual(self.tick()["reason"], "quota_exhausted")
            sync.assert_not_called()
        self.http.assert_called_once()
        self.assertEqual(self.one("SELECT attempts FROM jobs WHERE state<>'done'")[0], 0)
        self.quota(limit_jobs=2)
        self.assertEqual(self.tick()["status"], "done")

    def test_partial_download_spends_reservation_and_stops_after_three_attempts(self):
        self.http.side_effect = lambda *a, **k: Response(DATA[:3])
        for expected in ["queued","queued","failed","idle"]:
            self.assertEqual(self.tick()["status"], expected)
        self.assertEqual(tuple(self.one("SELECT jobs,reserved_bytes,actual_bytes FROM usage")),
                         (3,3*len(DATA),9))
        self.assertEqual(self.http.call_count, 3)
        self.scan.assert_not_called()
        self.assertEqual(list((self.root/"scratch").iterdir()), [])

    def test_expiry_during_sync_blocks_media_reservation(self):
        real_sync = worker.sync
        policy = worker.budget(self.root)
        def expire(db, root):
            real_sync(db, root)
            policy["expires"] = 0

        with patch.object(worker, "budget", return_value=policy), patch.object(worker, "sync", expire):
            self.assertEqual(self.tick()["reason"], "quota_exhausted")
        self.http.assert_not_called()
        self.assertEqual(tuple(self.one("SELECT state,attempts FROM jobs")), ("waiting",0))
        self.assertEqual(tuple(self.one("SELECT jobs,reserved_bytes FROM usage")), (0,0))

    def test_decoder_failure_redacts_diagnostics_and_byte_cap_survives_restart(self):
        self.quota(limit_bytes=len(DATA))
        self.scan.side_effect = screen.ScreenError("privateToken")
        result = self.tick()
        self.assertEqual(result, dict(status="queued", reason="decoder_rejected_input"))
        self.assertNotIn("privateToken", "".join(self.db.iterdump()))
        self.db.close()
        self.open_db()
        with patch.object(worker, "sync") as sync:
            self.assertEqual(self.tick()["reason"], "quota_exhausted")
            sync.assert_not_called()
        self.http.assert_called_once()
        self.propose.assert_not_called()
        self.assertEqual(self.one("SELECT attempts FROM jobs")[0], 1)

    def test_refresh_preserves_measured_duration_and_removal_revokes_match(self):
        self.assertEqual(self.tick()["status"], "done")
        rid = self.one("SELECT id FROM recordings")[0]
        segment = dict(recording=rid, t0=0, t1=12)
        matches.register(self.db, dict(id="fixture-game", group_id="fixture-group",
                                     segments=[segment], evidence="synthetic-owner",
                                     confirmed=True, continuous=True))
        self.export(dict(self.item, duration=0))
        self.assertEqual(self.tick()["status"], "idle")
        self.assertEqual(self.one("SELECT duration FROM recordings")[0], 12)
        self.assertEqual(matches.report(self.db)["full_matches"], 1)
        self.export()
        self.assertEqual(self.tick()["status"], "idle")
        self.assertEqual(matches.report(self.db)["full_matches"], 0)
        self.assertEqual(self.one("SELECT state FROM jobs")[0], "revoked")
        self.http.assert_called_once()

    def test_large_file_cannot_starve_smaller_item(self):
        self.export(dict(self.item,asset='large'), dict(self.item,id='second'))
        path=self.root/'manifests'/'owner.json'
        doc=json.loads(path.read_text())
        doc['assets']['large']=dict(url='https://media.invalid/big',bytes=100000)
        path.write_text(json.dumps(doc))
        self.assertEqual(self.tick()['status'],'done')
        self.assertEqual(self.one("SELECT count(*) FROM jobs WHERE state='waiting' AND attempts=0")[0],1)
        self.http.assert_called_once()

    def test_insufficient_scratch_space_waits_without_network(self):
        with patch.object(worker.shutil,'disk_usage') as disk:
            disk.return_value.free=0
            self.assertEqual(self.tick()['reason'],'disk_full')
        self.assertEqual(self.one("SELECT attempts FROM jobs")[0],0)
        self.http.assert_not_called()
        self.assertIsNone(self.one("SELECT * FROM usage"))

    def test_withdrawal_with_expired_quota_and_no_network(self):
        self.assertEqual(self.tick()['status'],'done')
        self.export()
        self.quota(expires=0)
        self.assertEqual(self.tick()['status'],'waiting')
        self.assertEqual(self.one("SELECT state FROM jobs")[0],'revoked')
        self.http.assert_called_once()

    def test_failure_to_write_receipt_does_not_finish_job(self):
        self.db.execute("""CREATE TRIGGER stop_receipt BEFORE INSERT ON receipts
                           BEGIN SELECT raise(ABORT,'write failed'); END""")
        self.assertEqual(self.tick()['status'],'queued')
        self.assertEqual(self.one("SELECT state FROM recordings")[0],'queued')
        self.assertEqual(self.one("SELECT stage FROM stages")[0],'screen')
        self.db.execute('DROP TRIGGER stop_receipt')
        self.assertTrue(self.tick()['cache_hit'])

    def test_rights_revoked_between_polls(self):
        worker.sync(self.db, self.root)
        self.export(dict(self.item, rights={"process":False}))
        self.assertEqual(self.tick()["status"], "idle")
        self.assertEqual(self.one("SELECT state FROM jobs")[0], "revoked")
        self.http.assert_not_called()
        self.scan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
