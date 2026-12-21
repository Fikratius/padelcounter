"""Owner checks on synthetic screening decisions. No original media involved."""
import json
import sqlite3
import unittest

from swoosh500 import catalog, matches, reviews


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.db = catalog.connect(":memory:")
        self.addCleanup(self.db.close)
        reviews.init(self.db)
        matches.init(self.db)
        self.sid = catalog.add_source(self.db, "manifest:owner")

    def record(self, name, intervals=None, sha=None, split="train", group=None, process=True):
        item = dict(id=name, version="1", camera=name, asset=name, duration=100,
                    sha256=catalog.uid(sha or name), split=split, group_id=group,
                    rights=dict(process=process))
        catalog.ingest_page(self.db, self.sid, [item])
        rid = catalog.uid(self.sid, name, "1")
        job = catalog.claim(self.db)
        if job:
            data = dict(intervals=intervals or [dict(start=0,end=100,kind="gameplay")])
            cache = item["sha256"]
            catalog.checkpoint(self.db,job,"screen",cache,data)
            catalog.checkpoint(self.db,job,"review",rid,dict(screen=cache),done=True)
        return rid

    def decide(self, mid, *parts, **fields):
        spec = dict(id=mid, group_id=mid, segments=list(parts), confirmed=True,
                    continuous=True, independent=False, evidence="owner-1")
        return matches.register(self.db, dict(spec, **fields))

    def test_multiple_matches_and_cameras(self):
        a,b = self.record("a"),self.record("b",group="multicam")
        first = dict(recording=a,t0=0,t1=50)
        second = dict(recording=a,t0=50,t1=100)
        view = dict(recording=b,t0=10,t1=60)
        m1 = self.decide("m1",first,view,independent=True)
        self.assertEqual(["a","b"], [s["camera"] for s in m1["segments"]])
        self.assertEqual(m1,self.decide("m1",first,view,independent=True))
        self.assertTrue(self.decide("m2",second,group_id="m1")["counted"])
        self.assertEqual(matches.report(self.db)["by_split"]["train"],2)
        self.assertEqual(catalog.overview(self.db)["with_reference"],1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM match_history").fetchone()[0],2)
        self.assertFalse(self.decide("m1",first,view,continuous=False)["counted"])
        self.assertEqual(catalog.overview(self.db)["full_matches"],1)

    def test_duplicate_sha_fingerprint_group_and_static_background(self):
        def part(name, **args):
            return dict(recording=self.record(name, **args),t0=10,t1=80)
        tokens = list("abcdef")
        self.decide("a",dict(part("a",group="court1"),visual=tokens,audio=tokens))
        for mid,reason,segment in [
            ("b","sha_overlap",part("b",sha="a")),
            ("c","audio_sequence",dict(part("c"),audio=list("yybcde"))),
            ("d","visual_sequence",dict(part("d"),visual=list("cdefxx"))),
            ("e","shared_group_id",part("e",group="court1"))]:
            result = self.decide(mid,segment)
            self.assertFalse(result["counted"])
            self.assertIn(reason,result["related"][0]["reasons"])
        for name in ("f","g"):
            self.assertTrue(self.decide(name,dict(part(name),visual=list("zzzzzz")))["counted"])

    def test_split_atomicity_and_revocation(self):
        a = dict(recording=self.record("a"),t0=0,t1=100,audio=list("abcd"))
        b = dict(recording=self.record("b",split="test"),t0=0,t1=100,audio=list("abcd"))
        self.decide("a",a)
        for args in [("ab",a,b),("b",b),("a",b)]:
            with self.assertRaisesRegex(ValueError,"split"):
                self.decide(*args)
        with self.assertRaisesRegex(sqlite3.IntegrityError,"split"):
            self.record("c",group="a",split="val")
        self.record("a")
        matches.init(self.db)
        self.assertEqual(matches.report(self.db)["full_matches"],1)
        self.record("a",process=False)
        self.assertEqual(matches.report(self.db)["full_matches"],0)
        self.assertEqual(catalog.overview(self.db)["full_matches"],0)

    def test_gaps_and_validation(self):
        intervals = [dict(start=0,end=30,kind="gameplay"),dict(start=30,end=40,kind="freeze"),
                     dict(start=40,end=100,kind="gameplay")]
        a = dict(recording=self.record("a",intervals),t0=0,t1=100)
        self.assertEqual(self.decide("m",a)["reason"],"unknown_gap")
        self.assertEqual(self.decide("m",dict(a,t1=30),dict(a,t0=40))["reason"],"unknown_gap")
        for t in (0,-1,101,True,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                self.decide("m",dict(a,t1=t))
        for override in (dict(confirmed="no"),dict(evidence=""),dict(owner=True)):
            with self.assertRaises(ValueError):
                self.decide("m",a,**override)

    def test_unknown_observation_and_automatic_motion_sequence(self):
        rows = [dict(start=0,end=10,kind="unknown"),dict(start=10,end=100,kind="gameplay")]
        a = dict(recording=self.record("a",rows),t0=0,t1=100)
        self.assertEqual(self.decide("a",a)["reason"],"unknown_gap")
        for mid in ("b","c"):
            rid = self.record(mid)
            windows = [dict(start=i,end=i+1,activity=True,quadrant_counts=[i]*4,
                            motion_fraction=.01*i) for i in range(5)]
            with self.db:
                self.db.execute("""UPDATE stages SET data=json_set(data,'$.metadata',json(?))
                                WHERE cache_key=?""", (json.dumps(dict(windows=windows)),catalog.uid(mid)))
            m = self.decide(mid,dict(recording=rid,t0=0,t1=100))
            self.assertEqual(m["counted"],mid=="b")
        self.assertIn("motion_sequence",m["related"][0]["reasons"])

    def test_failed_match_audit_revokes_until_revised(self):
        a = dict(recording=self.record("a"),t0=0,t1=100)
        self.decide("a",a)
        pending = matches.report(self.db)["audit"]["pending"]
        mid = next(x["id"] for x in pending if x["kind"]=="full_match")
        audit = matches.audit(self.db,dict(id=mid,error=True))
        self.assertEqual(audit["categories"]["full_match"]["errors"],1)
        self.assertEqual(catalog.overview(self.db)["full_matches"],0)
        self.assertFalse(self.decide("a",a)["counted"])
        self.assertTrue(self.decide("a",dict(a,t0=5),evidence="recheck")["counted"])

    def test_adaptive_audit(self):
        rows = [dict(start=i,end=i+1,kind="black") for i in range(40)]
        self.record("a",rows+[dict(start=40,end=100,kind="rally")])
        sample = matches.report(self.db)["audit"]
        self.assertEqual(len(sample["pending"]),3)
        bad = next(r for r in sample["pending"] if r["kind"]=="black")
        vote = dict(id=bad["id"],error=True)
        stats = matches.audit(self.db,vote)["categories"]["black"]
        self.assertEqual(stats["requested"],8)
        self.assertIsNone(stats["baseline_estimate"])
        with self.assertRaises(ValueError):
            matches.audit(self.db,vote)


if __name__ == "__main__":
    unittest.main()
