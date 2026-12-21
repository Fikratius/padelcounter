"""Synthetic owner dashboard fixtures. No network, decoder or experiment weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from swoosh500 import catalog, clips, counters, experiment, reviews, screen, worker


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = worker.init(self.root)
        self.addCleanup(self.db.close)
        self.serial = 0

    def report(self):
        result = counters.report(self.db)
        json.dumps(result, allow_nan=False)
        return result

    def test_empty_owner_dashboard(self):
        before = self.db.total_changes
        result = self.report()
        self.assertEqual(self.db.total_changes, before)
        for key in ("processed","cache_hits","unique_originals","used_train_labels"):
            self.assertEqual(result[key], 0)
        for key in ("coverage","gpu_minutes","forecast_seconds"):
            self.assertIsNone(result[key])

    def test_sha_dedup_roles_decoded_windows_and_withdrawal(self):
        original = self.root/"synthetic"
        original.write_bytes(b"synthetic-only")
        item = dict(id="first",version="1",asset="fixture",rights={"process": True},
                    sha256=worker.digest(original),duration=140,split="train")
        a = catalog.add_source(self.db,"manifest:a")
        b = catalog.add_source(self.db,"manifest:b")
        catalog.ingest_page(self.db, a, [item])
        catalog.ingest_page(self.db, b, [dict(item,id="alias"),dict(item,id="new",version="2")])
        windows = [dict(start=0,end=5,warmup=True),
                   dict(start=5,end=20,court=True,net=True,rallies=1),
                   dict(start=20,end=80,camera_test=True),
                   dict(start=80,end=90,corrupt=True),dict(start=90,end=100,time_jump=True),
                   dict(start=100,end=110),dict(start=110,end=140,unsampled=True)]
        data = dict(metadata=dict(duration_s=140,sampled_seconds=110),intervals=screen.classify(windows))
        with patch.object(screen,"screen_file",return_value=data), patch.object(clips,"propose",return_value=[]):
            for _ in range(3):
                job = catalog.claim(self.db)
                record = self.db.execute("SELECT * FROM recordings WHERE id=?",(job["recording"],)).fetchone()
                worker.process(self.db,job,dict(record),original,self.root)
        status = self.report()
        self.assertEqual(status["processed"], 3)
        self.assertEqual(status["unique_originals"], 1)
        self.assertEqual(status["cache_hits"], 1)
        self.assertEqual(status["duration_seconds"], 140)
        self.assertEqual(status["sampled_seconds"], 110)
        self.assertEqual(status["decoded_seconds"], 90)
        self.assertAlmostEqual(status["coverage"], 90/140)
        self.assertEqual(status["useful_fragments"], 2)
        self.assertEqual(status["useful_seconds"], 20)
        self.assertEqual(status["discarded_minutes"], 1)
        self.assertEqual(status["unknown_seconds"], 60)
        self.assertEqual(status["by_kind"]["corrupt"], {"count":1,"seconds":10})
        self.assertEqual(sum(r["seconds"] for r in status["by_role"].values()), 140)
        # A final checkpoint can outlive a worker crash before the receipt write.
        with self.db:
            self.db.execute("DELETE FROM receipts WHERE cache_hit=1")
        self.assertEqual(self.report()["missing_receipts"], 1)
        self.assertEqual(self.report()["cache_hits"], 0)
        catalog.ingest_page(self.db,b,[],snapshot="b")
        self.assertEqual(self.report()["processed"], 1)
        catalog.ingest_page(self.db,a,[],snapshot="a")
        self.assertEqual(self.report()["duration_seconds"], 0)
        self.assertIsNone(self.report()["coverage"])

    def event(self, probability, answer=None, split="train"):
        self.serial += 1
        name = f"synthetic-{self.serial}"
        tid = reviews.add_task(self.db, dict(
            match_id=name,source_id="synthetic",episode_id=name,clip_path=name+".mp4",
            split=split,question="net",model_version="demo",training=True,
            pts=[0,1],time_base=[1,30],prediction={"probability":probability}))
        if answer:
            reviews.adjudicate(self.db,tid,dict(answer=answer))
        return tid

    def test_training_usage_counts_only_valid_runs_once(self):
        self.event(.15,"no")
        correction = self.event(.45,"yes")
        self.event(.9,"no","test")
        self.assertEqual(experiment.run(self.db)["status"], "blocked")
        self.assertEqual(self.report()["used_train_labels"], 0)
        self.assertEqual(self.report()["confirmed_corrections"], 1)
        validation = self.event(.1,"no","val")
        self.event(.7,"yes","val")
        self.assertEqual(experiment.run(self.db)["status"], "completed")
        self.assertEqual(self.report()["used_train_labels"], 2)
        self.event(.8,"yes")
        experiment.run(self.db)
        self.assertEqual(self.report()["valid_experiments"], 2)
        self.assertEqual(self.report()["used_train_labels"], 3)
        reviews.adjudicate(self.db,validation,dict(answer="revoke"))
        self.assertEqual(self.report()["used_train_labels"], 0)
        self.assertEqual(self.report()["valid_experiments"], 0)
        self.event(.25,"no","val")
        experiment.run(self.db)
        self.assertEqual(self.report()["used_train_labels"], 3)
        reviews.adjudicate(self.db,correction,dict(answer="no"))
        self.assertEqual(self.report()["used_train_labels"], 0)
        self.assertEqual(self.report()["confirmed_corrections"], 0)

    def test_dispute_is_not_yet_a_correction(self):
        tid = self.event(.75)
        for voter, answer in enumerate(("yes","no","no")):
            reviews.answer(self.db,str(voter),tid,dict(answer=answer),owner=True)
        self.assertEqual(self.report()["disputed_tasks"], 1)
        self.assertEqual(self.report()["confirmed_corrections"], 0)
        reviews.adjudicate(self.db,tid,dict(answer="no"))
        self.assertEqual(self.report()["disputed_tasks"], 0)
        self.assertEqual(self.report()["confirmed_corrections"], 1)
        self.assertEqual(self.report()["used_train_labels"], 0)


if __name__ == "__main__":
    unittest.main()
