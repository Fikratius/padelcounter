"""Private catalogue, owner exports and durable leases. All fixtures are local JSON."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from swoosh500 import catalog, reviews, worker


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = worker.init(self.root)
        self.addCleanup(self.db.close)
        self.sid = catalog.add_source(self.db, catalog.PLAI, 'owner')
        self.folder = self.root / 'manifests'
        self.path = self.folder / 'owner.json'
        self.row = dict(id='-42_1', version='123', date=123, asset='file',
                        sha256=catalog.uid('example'), duration=0, split='train',
                        rights={'process': True, 'training': True, 'public': False})

    def source(self):
        return dict(self.db.execute('SELECT * FROM sources WHERE id=?', (self.sid,)).fetchone())

    def recording(self):
        return dict(self.db.execute('SELECT * FROM recordings').fetchone())

    def job(self):
        return dict(self.db.execute('SELECT * FROM jobs').fetchone())

    def put(self, *rows):
        doc = dict(items=list(rows), assets={'file': {'url': 'https://media.example/v?secret=1', 'bytes': 9}})
        self.path.write_text(json.dumps(doc))

    def snapshot(self, *rows):
        self.put(*rows)
        catalog.sync_inventory(self.db, self.source(), self.folder)

    def test_public_preview_replaced_once_and_ignored_after_vk_sync(self):
        card = dict(id='-42_1', date='2026-03-03', duration=60)
        catalog.ingest_page(self.db, self.sid, [card, card], preview=True)
        self.assertEqual(self.source()['reason'], 'public_listing_only')
        self.assertEqual(self.source()['synced'], 0)
        self.assertEqual(self.recording()['version'], 'listing-only')
        self.assertEqual(self.recording()['state'], 'metadata_only')
        self.assertEqual(catalog.overview(self.db)['discovered'], 1)
        self.assertIsNone(catalog.claim(self.db))
        api = dict(id='-42_1', date=123, version=123, duration=75)
        catalog.ingest_page(self.db, self.sid, [api], cursor=200)
        before = self.source()
        catalog.ingest_page(self.db, self.sid, [card], preview=True)
        self.assertEqual(self.source(), before)
        self.assertEqual(catalog.overview(self.db)['discovered'], 1)
        self.assertEqual(self.recording()['version'], '123')
        self.assertEqual(self.recording()['stamp'], '123')
        self.assertEqual(self.recording()['duration'], 75)
        self.snapshot(self.row)
        self.assertEqual(self.source()['cursor'], '200')
        self.assertEqual(catalog.overview(self.db)['discovered'], 1)
        self.assertEqual(catalog.claim(self.db)['recording'], self.recording()['id'])

    def test_preview_mid_scan_owner_mapping_and_rollback(self):
        catalog.ingest_page(self.db, self.sid, [dict(id='-42_2',version=40)], cursor=400)
        catalog.block(self.db, self.sid, 'blocked', 'vk_http_503')
        before = self.source()
        card = dict(id='-42_1', duration=300)
        catalog.ingest_page(self.db, self.sid, [card], cursor=0, preview=True)
        self.assertEqual(self.source(), before)
        with self.assertRaisesRegex(ValueError, 'duration'):
            catalog.ingest_page(self.db, self.sid, [dict(card,version=123,duration=-1)], cursor=600)
        self.assertEqual(self.source(), before)
        self.assertEqual(self.db.execute(
            "SELECT count(*) FROM recordings WHERE version='listing-only'").fetchone()[0], 1)
        self.snapshot(self.row)
        lease = catalog.claim(self.db)
        self.assertEqual(self.source()['cursor'], '400')
        self.assertEqual(self.source()['reason'], 'vk_http_503')
        catalog.ingest_page(self.db, self.sid, [dict(card,version=123)], cursor=600)
        catalog.ingest_page(self.db, self.sid, [card], preview=True)
        self.assertEqual(self.source()['cursor'], '600')
        self.assertEqual(self.source()['manifest_status'], 'ready')
        self.assertEqual(self.job(), lease)
        self.assertEqual(catalog.overview(self.db)['discovered'], 2)
        self.assertEqual(self.db.execute(
            "SELECT count(*) FROM recordings WHERE version='listing-only'").fetchone()[0], 0)

    def test_preview_cannot_inject_files_rights_or_versions(self):
        for field in [dict(asset='file'), dict(rights={'process':True}),
                      dict(version='123'), dict(url='https://media.example/private')]:
            with self.assertRaisesRegex(ValueError, 'public listing'):
                catalog.ingest_page(self.db, self.sid, [dict(id='-42_1', **field)], preview=True)
        with self.assertRaisesRegex(ValueError, 'reserved version'):
            self.snapshot(dict(self.row,version='listing-only'))
        with self.assertRaisesRegex(ValueError, 'only public VK'):
            catalog.ingest_page(self.db, catalog.add_source(self.db, 'file:other'),
                                [dict(id='-42_1')], preview=True)
        self.assertEqual(catalog.overview(self.db)['discovered'], 0)

    def test_skip_is_scoped_to_one_pass_and_does_not_spend_attempts(self):
        self.snapshot(self.row, dict(self.row, id='-42_2'), dict(self.row, id='-42_3'))
        first, second, third = [r[0] for r in self.db.execute('SELECT id FROM jobs ORDER BY rowid')]
        skip = {first, second} | {str(i) for i in range(1200)}
        self.assertEqual(catalog.claim(self.db, skip=skip)['id'], third)
        self.assertIsNone(catalog.claim(self.db, skip=skip))
        self.assertEqual([r[0] for r in self.db.execute(
            'SELECT attempts FROM jobs ORDER BY rowid')], [0,0,1])
        self.assertEqual(catalog.claim(self.db)['id'], first)
        self.assertEqual(catalog.claim(self.db, skip=[first])['id'], second)

    def test_only_the_running_unexpired_lease_can_be_renewed(self):
        self.snapshot(self.row)
        lease = catalog.claim(self.db, now=10, lease_seconds=20)
        expiry = catalog.renew(self.db, lease, 20, now=29)
        self.assertEqual(expiry, 49)
        self.assertEqual(self.job(), dict(lease, expires=49))
        self.assertIsNone(catalog.claim(self.db, now=30))
        with self.assertRaisesRegex(ValueError, 'lease lost'):
            catalog.renew(self.db, lease, now=49)
        replacement = catalog.claim(self.db, now=50)
        with self.assertRaisesRegex(ValueError, 'lease lost'):
            catalog.renew(self.db, lease, now=51)
        self.assertEqual(self.job(), replacement)
        self.snapshot()
        with self.assertRaisesRegex(ValueError, 'lease lost'):
            catalog.renew(self.db, replacement, now=52)

    @patch.dict(os.environ, {'SWOOSH_VK_TOKEN': ''})
    def test_seed_and_sync_keep_vk_cursor_and_manifest_independent(self):
        catalog.ingest_page(self.db, self.sid, [dict(id='-42_1', version=123)], cursor=400)
        before = self.source()
        self.put(self.row)
        for _ in range(2):
            self.assertEqual(worker.seed_plai(self.db), self.sid)
            worker.sync(self.db, self.root)
        s = self.source()
        self.assertEqual((s['cursor'], s['synced']), ('400', before['synced']))
        self.assertEqual((s['status'], s['reason']), ('blocked', 'vk_token_required'))
        self.assertEqual((s['manifest'], s['manifest_status'], s['manifest_reason']),
                         ('owner', 'ready', None))
        self.assertGreater(s['manifest_synced'], 0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM jobs').fetchone()[0], 1)
        self.assertNotIn('secret=', ''.join(self.db.iterdump()))
        catalog.ingest_page(self.db, self.sid, [dict(id='-42_1', version=123)], cursor=600)
        self.assertEqual(self.source()['manifest_synced'], s['manifest_synced'])
        self.assertEqual(self.source()['cursor'], '600')
        self.assertEqual(self.recording()['asset'], 'file')
        self.assertIsNotNone(catalog.claim(self.db))

    @patch.dict(os.environ, {'SWOOSH_VK_TOKEN': ''})
    def test_bad_snapshot_preserves_jobs_until_recovery(self):
        self.snapshot(self.row)
        before = self.job()
        for content in ('{', '{"items":[null]}', '{"items":[{"id":"wrong"}]}',
                        json.dumps(dict(items=[self.row], assets={}))):
            self.path.write_text(content)
            worker.sync(self.db, self.root)
            self.assertEqual(self.source()['manifest_reason'], 'manifest_missing_or_invalid')
            self.assertEqual(self.source()['reason'], 'vk_token_required')
            self.assertIsNone(catalog.claim(self.db))
            self.assertEqual(self.job(), before)
        self.snapshot(self.row)
        self.assertIsNotNone(catalog.claim(self.db))

    def test_complete_snapshot_removal_invalidates_inflight_lease(self):
        self.snapshot(self.row)
        lease = catalog.claim(self.db)
        catalog.checkpoint(self.db, lease, 'screen', 'screened', {'example': 1})
        self.snapshot()
        self.assertEqual(self.job()['state'], 'revoked')
        self.assertEqual(self.job()['checkpoint'], 'screened')
        self.assertEqual(self.recording()['sha'], self.row['sha256'])
        self.assertEqual(self.recording()['training'], 0)
        self.assertEqual(self.recording()['process'], 0)
        self.assertEqual(catalog.overview(self.db)['authorized'], 0)
        self.assertIsNone(catalog.claim(self.db))
        with self.assertRaisesRegex(ValueError, 'lease lost'):
            catalog.checkpoint(self.db, lease, 'review', 'old', {}, done=True)
        self.snapshot(self.row)
        fresh = catalog.claim(self.db)
        self.assertEqual(fresh['id'], lease['id'])
        self.assertNotEqual(fresh['lease'], lease['lease'])
        self.assertEqual(fresh['checkpoint'], 'screened')
        self.assertEqual(fresh['attempts'], 1)

    def test_owner_withdrawal_and_split_protection(self):
        self.snapshot(self.row)
        self.snapshot(dict(self.row, rights={'process':False}))
        self.assertIsNone(catalog.claim(self.db))
        self.assertEqual(self.job()['reason'], 'processing_not_granted')
        self.snapshot(self.row)
        self.snapshot(dict(id=self.row['id'], version=self.row['version']))
        self.assertEqual(self.job()['state'], 'revoked')
        self.assertEqual(self.recording()['split'], 'train')
        with self.assertRaisesRegex(ValueError, 'split'):
            self.snapshot(dict(self.row, split='test'))
        with self.assertRaisesRegex(ValueError, 'content changed'):
            self.snapshot(dict(self.row, sha256=catalog.uid('different')))
        self.assertEqual(self.job()['state'], 'revoked')

    def test_owner_changes_take_effect_on_existing_review_and_labels(self):
        self.snapshot(dict(self.row,rights=dict(process=True,training=True,public=True)))
        r=self.recording()
        tid=reviews.add_task(self.db,dict(match_id='recording:'+r['id'],source_id=self.sid,
            group_id=r['group_id'],episode_id='sample',clip_path='sample.mp4',
            question='serve',pts=[0,1],time_base=[1,25],training=True,masked=True,public=True))
        reviews.adjudicate(self.db,tid,{'answer':'yes'})
        version=reviews.export_dataset(self.db)['version']
        self.assertEqual(reviews.media_path(self.db,tid),'sample.mp4')
        self.snapshot(self.row)
        self.assertIsNone(reviews.media_path(self.db,tid))
        self.assertEqual(len(reviews.export_dataset(self.db)['labels']),1)
        self.snapshot(dict(self.row,rights={'process':True}))
        self.assertEqual(reviews.export_dataset(self.db)['labels'],[])
        self.assertIn(version,reviews.stats(self.db)['stale_versions'])
        self.assertEqual(reviews.media_path(self.db,tid,owner=True),'sample.mp4')
        self.snapshot()
        self.assertIsNone(reviews.media_path(self.db,tid,owner=True))

    def test_atomic_snapshot_and_changed_alias(self):
        self.snapshot(self.row)
        before = self.recording()
        for bad in [self.row, dict(id='another',version='1',duration=-1)]:
            with self.assertRaises(ValueError):
                self.snapshot(dict(self.row, rights={}), bad)
            self.assertEqual(self.recording(), before)
            self.assertEqual(self.job()['state'], 'queued')
        stale = self.source()
        self.put(self.row)
        catalog.add_source(self.db, catalog.PLAI, 'other')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            catalog.sync_inventory(self.db, stale, self.folder)
        self.assertEqual(self.source()['manifest_status'], 'waiting')
        self.assertIsNone(catalog.claim(self.db))

    def test_measured_duration_and_completed_work_survive_refresh(self):
        self.snapshot(self.row)
        lease = catalog.claim(self.db)
        catalog.checkpoint(self.db, lease, 'review', 'reviewed', {}, done=True)
        with self.db:
            self.db.execute('UPDATE recordings SET duration=4321.25')
        self.snapshot(dict(self.row, rights={'process':True, 'training':False}))
        self.assertEqual(self.recording()['training'], 0)
        self.assertEqual(self.recording()['duration'], 4321.25)
        self.assertEqual(self.recording()['state'], 'done')
        self.assertIsNone(catalog.claim(self.db))

    def test_expired_lease_resume_and_retry_limit(self):
        self.snapshot(self.row)
        first = catalog.claim(self.db, now=1, lease_seconds=10)
        self.assertIsNone(catalog.claim(self.db, now=10))
        second = catalog.claim(self.db, now=11, lease_seconds=10)
        self.assertNotEqual(second['lease'], first['lease'])
        self.assertEqual(second['attempts'], 2)
        third = catalog.claim(self.db, now=21, lease_seconds=10)
        self.assertEqual(third['attempts'], 3)
        self.assertIsNone(catalog.claim(self.db, now=31))
        self.snapshot(self.row)
        self.assertEqual((self.job()['state'], self.job()['reason']), ('failed', 'retry_limit'))
        self.assertIsNone(catalog.claim(self.db))

    def test_live_and_metadata_excluded_from_original_sample(self):
        self.snapshot(dict(self.row, live=True), dict(id='metadata', version=1))
        self.assertEqual(catalog.overview(self.db)['authorized'], 0)
        self.assertEqual(catalog.random_sample(self.db), [])
        self.assertIsNone(catalog.claim(self.db))
        self.snapshot(self.row)
        self.assertEqual(len(catalog.random_sample(self.db)), 1)
        self.assertIsNotNone(catalog.claim(self.db))

    def test_old_schema_migrates_without_losing_source(self):
        path = self.root/'old.sqlite'
        legacy = sqlite3.connect(path)
        with legacy:
            legacy.execute("""CREATE TABLE sources(id TEXT PRIMARY KEY,locator TEXT UNIQUE,
                kind TEXT,manifest TEXT,cursor TEXT,status TEXT,reason TEXT,synced REAL)""")
            legacy.execute("""INSERT INTO sources VALUES(?,?,'vk','owner','100','blocked','vk_api_15',1)""",
                           (self.sid, catalog.PLAI))
        legacy.close()
        for _ in range(2):
            upgraded = catalog.connect(path)
            row = upgraded.execute('SELECT * FROM sources').fetchone()
            self.assertEqual((row['cursor'],row['reason'],row['manifest_status']),
                             ('100','vk_api_15','waiting'))
            upgraded.close()


if __name__ == '__main__':
    unittest.main()
