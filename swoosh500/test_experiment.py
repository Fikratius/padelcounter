"""Synthetic scores only. These fixtures say nothing about camera performance."""
import json
import sqlite3
import unittest

from swoosh500 import experiment, reviews


class EventExperimentTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        reviews.init(self.db)
        experiment.init(self.db)
        self.serial = 0

    def example(self, p, answer, split="train", q="net", model="sim-1", training=True):
        self.serial += 1
        name = f"synthetic-{self.serial}"
        spec = dict(match_id=name, source_id="fixture", episode_id=f"ep-{name}",
                    pts=[30, 31, 33], time_base=[1, 25], model_version=model, split=split,
                    question=q, clip_path=name+".mp4", training=training,
                    prediction={"probability": p})
        tid = reviews.add_task(self.db, spec)
        if answer:
            reviews.adjudicate(self.db, tid, {"answer": answer})
        return tid

    def cohort(self, q="net", val_negative=.2, val_positive=.43):
        a = self.example(.15, "no", q=q)
        b = self.example(.45, "yes", q=q)
        c = self.example(val_negative, "no", "val", q)
        d = self.example(val_positive, "yes", "val", q)
        return a, b, c, d

    def test_explicit_blockers(self):
        self.assertEqual(experiment.report(self.db)["status"], "not_run")
        result = experiment.run(self.db)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reason"], "no_eligible_event_labels")
        self.example(.15, "no")
        self.example(.45, "yes")
        self.example(.9, "yes", "val")
        self.assertEqual(experiment.run(self.db)["comparisons"][0]["reason"], "val_needs_both_classes")
        self.example(.1, "no", "val", model="different")
        self.example(.1, "no", "val", q="serve")
        self.assertEqual(experiment.run(self.db)["status"], "blocked")

    def test_improvement_is_traceable_idempotent_and_never_promoted(self):
        _, error, _, _ = self.cohort()
        run = experiment.run(self.db)
        self.assertEqual(run, experiment.run(self.db))
        self.assertEqual(experiment.report(self.db)["runs"], [run])
        self.assertEqual(run["status"], "completed")
        self.assertFalse(run["promoted"])
        self.assertEqual(run["dataset_version"], reviews.export_dataset(self.db)["version"])
        result, = run["comparisons"]
        self.assertAlmostEqual(result["candidate_threshold"], .30)
        self.assertEqual(result["decision"], "review_required")
        self.assertEqual(result["before"]["accuracy"], .5)
        self.assertEqual(result["after"]["accuracy"], 1.)
        self.assertEqual(result["delta_balanced_accuracy"], .5)
        correction, = [e for e in run["train"] if e["task_id"] == error]
        self.assertEqual(result["correction_label_ids"], [correction["label_id"]])
        self.assertNotEqual(run["train"][0]["match_id"], run["val"][0]["match_id"])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM review_predictions").fetchone()[0], 4)
        json.dumps(run, allow_nan=False)

    def test_regression_rejected_and_validation_cannot_change_training(self):
        _, _, negative, _ = self.cohort(q="serve", val_negative=.4, val_positive=.8)
        first = experiment.run(self.db)
        original, = first["comparisons"]
        self.assertEqual(original["decision"], "reject")
        self.assertEqual(original["after"]["false_positive"], 1)
        reviews.adjudicate(self.db, negative, dict(answer="revoke"))
        stale = experiment.report(self.db)["runs"][0]
        self.assertEqual(stale["status"], "stale")
        self.assertEqual(stale["comparisons"][0]["decision"], "invalidated")
        self.assertTrue(stale["requires_rebuild"])
        self.assertEqual(experiment.run(self.db)["status"], "blocked")
        self.example(.25, "no", "val", "serve")
        last = experiment.run(self.db)
        self.assertNotEqual(first["run_id"], last["run_id"])
        self.assertEqual(first["dataset_version"], last["dataset_version"])
        self.assertEqual(original["candidate_version"], last["comparisons"][0]["candidate_version"])
        self.assertEqual(original["candidate_threshold"], last["comparisons"][0]["candidate_threshold"])

    def test_train_revocation_propagates(self):
        _, error, _, _ = self.cohort()
        old = experiment.run(self.db)
        reviews.adjudicate(self.db, error, {"answer": "no"})
        invalid = experiment.report(self.db)["runs"][0]
        self.assertEqual(invalid["revoked_label_ids"], old["comparisons"][0]["correction_label_ids"])
        self.assertTrue(invalid["requires_rebuild"])
        self.assertEqual(experiment.run(self.db)["status"], "blocked")

    def test_holdout_controls_unconfirmed_and_unlicensed_data_are_excluded(self):
        self.cohort()
        before = experiment.run(self.db)
        self.example(.99, "no", "test")
        self.example(.18, "yes", training=False)
        self.example(.19, None)
        self.assertEqual(before, experiment.run(self.db))
        self.example(True, "yes")
        self.example(.7, "no", model="unspecified")
        changed = experiment.run(self.db)
        self.assertEqual(changed["train"], before["train"])
        self.assertEqual(changed["skipped"], dict(missing_probability=1, missing_model_version=1))

    def test_no_training_mistake_no_candidate(self):
        for split in ("train", "val"):
            self.example(.12, "no", split)
            self.example(.72, "yes", split)
        result = experiment.run(self.db)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["comparisons"][0]["reason"], "no_confirmed_training_error")
        self.assertEqual(result["train"], [])


if __name__ == "__main__":
    unittest.main()
