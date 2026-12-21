import json
import sqlite3
import unittest

from swoosh500 import catalog, reviews as r


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        r.init(self.db)
        self.spec = dict(match_id="match-a", source_id="private-source", episode_id="ep",
                         question="net", model_version="model-a", prediction={"answer": "secret"},
                         clip_path="private.mp4", pts=[200, 201, 203, 208, 221],
                         time_base=[1, 25], reference_frame=1, public=True, masked=True, training=True)

    def add(self, **kw):
        return r.add_task(self.db, self.spec | kw)

    def labels(self):
        return r.export_dataset(self.db)["labels"]

    def test_blind_idempotent_task_and_direct_access(self):
        tid = self.add()
        self.assertEqual(self.add(), tid)
        self.assertEqual(self.add(episode_id="almost", reference_frame=2), tid)
        other = self.add(episode_id="later", reference_frame=4, priority=1)
        self.assertEqual(r.task(self.db, "a")["id"], other)
        self.assertEqual(r.media_path(self.db, tid), "private.mp4")
        view = r.task(self.db, "a", tid)
        self.assertEqual(view["media_times"], [0, .04, .12, .32, .84])
        self.assertEqual(view["media"], "/media/" + tid)
        for forbidden in ("private", "model-a", "secret", "match-a"):
            self.assertNotIn(forbidden, json.dumps(view))
        with self.assertRaises(ValueError):
            self.add(pts=[0, 1, 2])

    def test_private_holdout_and_related_recordings(self):
        for options in (dict(masked=False), dict(split="test"), dict(public="yes")):
            with self.assertRaises(ValueError):
                self.add(**options)
        tid = self.add(split="test", public=False, group_id="same")
        self.assertIsNone(r.task(self.db, "guest"))
        self.assertIsNone(r.task(self.db, "guest", tid))
        self.assertIsNone(r.media_path(self.db, tid))
        self.assertIsNone(r.task(self.db, "staff", owner=True))
        self.assertEqual(r.media_path(self.db, tid, owner=True), "private.mp4")
        with self.assertRaises(LookupError):
            r.answer(self.db, "a", tid, {"answer": "yes"})
        with self.assertRaises(ValueError):
            self.add(group_id="same", match_id="replay", clip_path="other.mp4")
        r.adjudicate(self.db, tid, {"answer": "yes"})
        self.assertEqual(self.labels(), [])

    def test_votes_are_blind_versioned_and_retry_safe(self):
        tid = self.add()
        def vote(voter, value, revision=0):
            return r.answer(self.db, voter, tid, dict(answer=value, revision=revision))
        first = vote("alice", "no")
        self.assertIsNone(r.task(self.db, "alice"))
        self.assertEqual(first, vote("alice", "no"))
        self.assertEqual(r.task(self.db, "bob", tid)["history"], [])
        with self.assertRaises(ValueError):
            vote("bob", "yes", 1)
        changed = vote("alice", "yes", 1)
        self.assertEqual(changed["mine"]["revision"], 2)
        self.assertEqual([v["answer"] for v in changed["history"]], ["no", "yes"])
        with self.assertRaises(ValueError):
            vote("alice", "no")
        vote("bob", "yes")
        vote("dave", "unclear")
        self.assertEqual(r.stats(self.db)["states"], {"open": 1})
        vote("carol", "yes")
        self.assertEqual(r.stats(self.db)["states"], {"candidate": 1})
        self.assertEqual(self.labels(), [])
        self.assertIsNone(r.task(self.db, "new"))
        vote("carol", "revoke", 1)
        self.assertEqual(r.task(self.db, "new")["id"], tid)
        self.assertEqual(r.stats(self.db)["revisions"], 6)

    def test_disputed_question_waits_for_expert(self):
        tid = self.add()
        for voter, value in enumerate(["yes", "yes", "no", "yes", "yes"]):
            r.answer(self.db, str(voter), tid, dict(answer=value))
            if voter == 2:
                self.assertEqual(r.stats(self.db)["states"], {"disagreement": 1})
        self.assertEqual(r.stats(self.db)["states"], {"expert": 1})
        self.assertEqual(self.labels(), [])
        self.assertIsNone(r.task(self.db, "sixth"))
        r.adjudicate(self.db, tid, dict(answer="no"))
        self.assertEqual(self.labels()[0]["answer"], "no")

    def test_edit_invalidates_only_dependent_snapshots_and_preserves_audit(self):
        tid = self.add()
        r.answer(self.db, "a", tid, dict(answer="yes"))
        empty = r.export_dataset(self.db)
        decision = r.adjudicate(self.db, tid, dict(answer="yes"))
        self.assertEqual(r.adjudicate(self.db, tid, dict(answer="yes")), decision)
        original = r.export_dataset(self.db)
        self.assertEqual(original, r.export_dataset(self.db))
        self.assertEqual(original["labels"][0]["label_id"], decision["label_id"])
        r.answer(self.db, "b", tid, dict(answer="no"))
        self.assertEqual(original, r.export_dataset(self.db))
        r.answer(self.db, "a", tid, dict(answer="no", revision=1))
        self.assertEqual(r.export_dataset(self.db), empty)
        self.assertEqual(r.stats(self.db)["stale_versions"], [original["version"]])
        updated = r.adjudicate(self.db, tid, dict(answer="no"))
        self.assertEqual(updated["revision"], 2)
        self.assertEqual(self.labels()[0]["answer"], "no")
        r.adjudicate(self.db, tid, dict(answer="revoke"))
        self.assertEqual(self.labels(), [])
        self.assertEqual(len(r.stats(self.db)["stale_versions"]), 2)

    def test_exact_pts_rotation_and_independent_fields(self):
        tid = self.add(question="ball", rotation=90, media_times=[0, .02, .10, .20, .30])
        body = dict(answer="visible", frame=3, x=.25, y=.75)
        mine = r.answer(self.db, "v", tid, body)["mine"]
        self.assertEqual(mine["x"], .25)
        r.adjudicate(self.db, tid, body)
        label = self.labels()[0]
        self.assertEqual((label["x"], label["y"], label["pts"]), (.75, .75, 208))
        t2 = self.add(question="winner", near_team=1)
        r.adjudicate(self.db, t2, body | {"answer": "far"})
        t3 = self.add(question="winner", clip_version="2", near_team=None)
        r.adjudicate(self.db, t3, {"answer": "near"})
        self.assertEqual(len(self.labels()), 2)
        self.assertNotIn("x", self.labels()[1])
        self.assertEqual(self.labels()[1]["team"], 0)
        self.assertEqual(self.labels()[1]["reference_pts"], 201)
        r.adjudicate(self.db, self.add(question="outcome"), dict(answer="second_serve"))
        self.assertNotIn("team", self.labels()[-1])

    def test_validation_controls_and_training_rights(self):
        for i, options in enumerate([dict(training=False), dict(split="val"), dict(control_answer="yes")]):
            tid = self.add(match_id=str(i), clip_path=f"{i}.mp4", **options)
            r.answer(self.db, "a", tid, dict(answer="no"))
            r.adjudicate(self.db, tid, dict(answer="yes"))
        self.assertEqual(self.labels(), [])
        self.assertEqual(r.stats(self.db)["controls"], {"incorrect": 1})

    def test_rejects_malformed_inputs_before_writing(self):
        for changes in [dict(pts=[1, 2, 2]), dict(pts=[1, 0]), dict(media_times=[0, .2]),
                        dict(time_base=[0, 1]), dict(near_team=True), dict(question="anything"),
                        dict(reference_frame=-1), dict(context=[1, 8]), dict(clip_path="../file")]:
            with self.assertRaises(ValueError):
                self.add(**changes)
        tid = self.add()
        for changes in [dict(answer="near"), dict(voter="other"), dict(revision=True),
                        dict(confidence=float("nan")), dict(x=.1), dict(frame=6),
                        dict(start_frame=2, end_frame=1), dict(order="unknown"),
                        dict(answer="skip", x=.3, y=.3, frame=0)]:
            with self.assertRaises(ValueError):
                r.answer(self.db, "guest", tid, dict(answer="yes") | changes)
        self.assertEqual(r.stats(self.db)["revisions"], 0)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])


class CatalogueRightsTests(unittest.TestCase):
    def setUp(self):
        self.db = catalog.connect(":memory:")
        self.addCleanup(self.db.close)
        r.init(self.db)
        self.sid = catalog.add_source(self.db, "manifest:owner")
        self.row = dict(id="external", version="1", asset="first", sha256=catalog.uid("first"),
                        group_id="one", split="train",
                        rights=dict(process=True, public=True, training=True))
        catalog.ingest_page(self.db, self.sid, [self.row])
        self.rid = catalog.uid(self.sid, "external", "1")
        self.spec = dict(match_id="recording:"+self.rid, source_id=self.sid, group_id="one",
                         episode_id="ep", question="net", pts=[1, 2], time_base=[1, 25],
                         public=True, training=True, masked=True, clip_path="first.mp4")

    def change(self, **rights):
        self.row["rights"].update(rights)
        catalog.ingest_page(self.db, self.sid, [self.row])

    def blocked(self, tid, owner):
        self.assertIsNone(r.task(self.db, "guest", tid, owner=owner))
        self.assertIsNone(r.media_path(self.db, tid, owner=owner))
        with self.assertRaises(LookupError):
            r.answer(self.db, "guest", tid, dict(answer="yes"), owner=owner)
        if owner:
            with self.assertRaises(LookupError):
                r.adjudicate(self.db, tid, dict(answer="yes"))

    def test_processing_revoked_skips_queued_and_direct_tasks_even_for_owner(self):
        published = r.add_task(self.db, self.spec | dict(priority=99))
        private = r.add_task(self.db, self.spec | dict(question="serve", clip_path="closed.mp4",
                                                       public=False, priority=98))
        standalone = r.add_task(self.db, self.spec | dict(match_id="synthetic", group_id="demo",
                                source_id="demo-twin", clip_path="synthetic.mp4"))
        self.assertEqual(r.task(self.db, "visitor")["id"], published)
        self.assertIsNotNone(r.media_path(self.db, private, owner=True))
        self.change(process=False)
        for owner in (False, True):
            self.blocked(published, owner)
            self.blocked(private, owner)
            self.assertEqual(r.task(self.db, "visitor", owner=owner)["id"], standalone)
        self.assertEqual(r.stats(self.db)["tasks"], 1)
        with self.assertRaises(ValueError):
            r.add_task(self.db, self.spec)

    def test_public_and_training_are_independent(self):
        tid = r.add_task(self.db, self.spec)
        r.adjudicate(self.db, tid, dict(answer="yes"))
        original = r.export_dataset(self.db)
        self.assertEqual(len(original["labels"]), 1)
        self.change(public=False)
        self.blocked(tid, False)
        self.assertEqual(r.media_path(self.db, tid, owner=True), self.spec["clip_path"])
        self.assertEqual(r.export_dataset(self.db), original)
        self.change(training=False)
        self.assertEqual(r.stats(self.db)["stale_versions"], [original["version"]])
        self.assertEqual(r.export_dataset(self.db)["labels"], [])
        self.change(training=True)
        self.assertEqual(r.export_dataset(self.db)["labels"], [])

    def test_external_id_remains_bound_to_deleted_version(self):
        tid = r.add_task(self.db, self.spec | dict(match_id="external"))
        r.adjudicate(self.db, tid, dict(answer="no"))
        version = r.export_dataset(self.db)["version"]
        second = self.row | dict(version="2", asset="second", sha256=catalog.uid("second"))
        catalog.ingest_page(self.db, self.sid, [second])
        with self.assertRaises(ValueError):
            r.add_task(self.db, self.spec | dict(match_id="external", episode_id="ambiguous"))
        with self.db:
            self.db.execute("DELETE FROM jobs WHERE recording=?", (self.rid,))
            self.db.execute("DELETE FROM recordings WHERE id=?", (self.rid,))
        r.init(self.db)
        self.blocked(tid, True)
        self.blocked(tid, False)
        self.assertEqual(r.stats(self.db)["stale_versions"], [version])
        self.assertEqual(r.export_dataset(self.db)["labels"], [])

    def test_snapshot_withdrawal_and_legacy_binding(self):
        tid = r.add_task(self.db, self.spec)
        with self.db:
            self.db.execute("DELETE FROM review_origins")
        self.assertIsNone(r.media_path(self.db, tid, owner=True))
        r.init(self.db)
        self.assertIsNotNone(r.media_path(self.db, tid))
        r.adjudicate(self.db, tid, dict(answer="yes"))
        original = r.export_dataset(self.db)
        catalog.ingest_page(self.db, self.sid, [], snapshot="owner")
        self.blocked(tid, True)
        self.assertEqual(r.stats(self.db)["stale_versions"], [original["version"]])
        self.assertEqual(r.export_dataset(self.db)["labels"], [])

    def test_missing_original_or_conflicting_provenance(self):
        for changes in (dict(match_id="recording:missing"), dict(match_id="unknown"),
                        dict(group_id="unrelated"), dict(source_id="demo-twin"), dict(split="val")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                r.add_task(self.db, self.spec | changes)
        spec = self.spec | dict(match_id=self.rid)
        del spec["group_id"]
        tid = r.add_task(self.db, spec)
        self.assertEqual(self.db.execute("SELECT group_id FROM review_tasks WHERE id=?",
                                         (tid,)).fetchone()[0], "one")
        with self.db:
            self.db.execute("UPDATE recordings SET state='live' WHERE id=?", (self.rid,))
        self.blocked(tid, True)


if __name__ == "__main__":
    unittest.main()
