"""Real loopback HTTP and SQLite with explicitly synthetic records, no cloud."""
import http.client
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from . import catalog, events, providers, reviews, server, worker


class Browser:
    def __init__(self, httpd, owner=False):
        self.address = httpd.server_address
        self.headers = {}
        if owner:
            self.headers['Authorization'] = 'Bearer ' + httpd.key.decode()

    def call(self, path, body=None, code=200, **extra):
        con = http.client.HTTPConnection(*self.address, timeout=5)
        try:
            headers = dict(self.headers, **extra)
            if body is not None:
                headers['Content-Type'] = 'application/json'
            con.request('GET' if body is None else 'POST', path,
                        None if body is None else json.dumps(body), headers)
            response = con.getresponse()
            data = response.read()
            if response.status != code:
                raise AssertionError((path, response.status, code, data[:150]))
            if response.getheader('Set-Cookie'):
                self.headers['Cookie'] = response.getheader('Set-Cookie').split(';')[0]
            if response.getheader('Content-Type').startswith('application/json'):
                result = json.loads(data)
                if 'csrf' in result:
                    self.headers['X-CSRF'] = result['csrf']
                return result
            return data
        finally:
            con.close()


class ServerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.httpd = server.make_server(self.root)
        self.db = worker.init(self.root)
        self.addCleanup(self.db.close)
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       kwargs={'poll_interval': .02}, daemon=True)
        self.thread.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.thread.join, 3)
        self.addCleanup(self.httpd.shutdown)
        self.owner = Browser(self.httpd, True)
        self.a = Browser(self.httpd)
        self.index = 0

    def example(self, p=.45, split='train', public=False):
        self.index += 1
        ref = 'sim-' + str(self.index)
        (self.root/'media'/(ref+'.mp4')).write_bytes(b'0123456789')
        return reviews.add_task(self.db, dict(
            match_id=ref, source_id='fixture', episode_id=ref, pts=[951,952,955], time_base=[1,25],
            model_version='sim-1', question='net', split=split, clip_path=ref+'.mp4',
            public=public, training=True, masked=True, prediction={'probability':p}))

    def status(self):
        return self.owner.call('/api/owner/status')

    def test_owner_auth_and_paths(self):
        for path in ('/', '/review.css', '/owner', '/owner.js', '/review.js'):
            self.assertTrue(self.a.call(path))
        self.a.call('/', code=403, Host='untrusted.invalid')
        for path in ('/owner.key', '/state.sqlite', '/static/../owner.key', '/api/owner'):
            self.a.call(path, code=404)
        self.a.call('/api/owner/status', code=401)
        self.a.call('/api/owner/sources', {}, 401)
        self.a.call('/api/task?private=1', code=401)
        self.assertEqual(self.status()['catalog']['sources'][0]['grant']['public'], 0)
        self.owner.call('/api/owner/sources', dict(locator='folder:pilot'))
        self.owner.call('/api/owner/sources', dict(locator='folder:pilot'))
        self.assertEqual(len(self.status()['catalog']['sources']), 2)
        self.owner.call('/api/owner/sources', dict(locator='file:/etc/passwd'), 400)
        self.assertEqual((self.root/'owner.key').stat().st_mode & 0o777, 0o600)
        self.assertEqual(server.owner_key(self.root).encode(), self.httpd.key)

    def test_private_and_test_direct_links_blocked_and_ranges(self):
        for split in ('train','test'):
            tid = self.example(split=split)
            self.a.call('/api/task?id='+tid, code=404)
            self.a.call('/media/'+tid, code=404)
            self.a.call('/media/'+tid+'?private=1', code=401)
            self.assertEqual(self.owner.call('/media/'+tid+'?private=1'), b'0123456789')
        self.assertIsNone(self.a.call('/api/task')['task'])
        tid = self.example(public=True)
        media = '/media/'+tid
        self.assertEqual(self.a.call(media, Range='bytes=1-3', code=206), b'123')
        self.assertEqual(self.a.call(media, Range='bytes=-2', code=206), b'89')
        self.assertEqual(self.a.call(media, Range='bytes=9-', code=206), b'9')
        for value in ('bytes=12-','bytes=8-5','bytes=1-2,4-5','bytes=-0'):
            self.a.call(media, Range=value, code=416)
        self.assertEqual(len(self.status()['pending']), 2)

    def test_owner_withdrawal_reopens_review_and_test_cannot_be_released(self):
        private=self.example(split='test')
        self.owner.call('/api/owner/release',dict(task_id=private,revision=0,
                        approve=True,mask_checked=True),400)
        task=self.example(public=True)
        self.owner.call('/api/owner/adjudicate',dict(task_id=task,answer='yes'))
        self.assertIsNone(self.a.call('/api/task')['task'])
        self.owner.call('/api/owner/adjudicate',dict(task_id=task,answer='revoke',revision=1))
        self.assertEqual(self.a.call('/api/task')['task']['id'],task)
        self.assertEqual(self.status()['pending'][0]['revision'],2)

    def test_csrf_private_votes_and_limits(self):
        self.enterContext(patch.object(server.time, 'time', return_value=1700000010))
        tid = self.example(public=True)
        self.a.call('/api/task')
        base = dict(task_id=tid, answer='yes')
        self.a.call('/api/answer', base, 403, **{'X-CSRF':'bad'})
        self.a.call('/api/answer', dict(base,voter='xxx'), 400)
        self.a.call('/api/answer', dict(base,owner=True), 400)
        self.a.call('/api/answer', dict(base,task_id=self.example()), 404)
        for _ in range(27):
            self.a.call('/api/answer', base)
        self.a.call('/api/answer', base, 429)
        self.assertEqual(self.status()['reviews']['revisions'], 1)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'media tools required')
    def test_synthetic_mp4_from_owner_inventory_to_verified_experiment(self):
        self.enterContext(patch.dict(os.environ, {'PATH':os.environ['PATH'],'SWOOSH_CLOUD_WORKER':'1',
                          'SWOOSH_MEDIA_HOSTS':'media.invalid'}, clear=True))
        self.enterContext(patch.object(worker.platform,'system',return_value='Linux'))
        original=self.root/'generated.mp4'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi',
                        '-i','testsrc2=s=160x90:r=20:d=4','-threads','1',
                        '-c:v','libx264',str(original)],check=True)
        payload=original.read_bytes()
        sha=hashlib.sha256(payload).hexdigest()

        class FakeMedia(io.BytesIO):
            def getheader(self, name):
                return str(len(payload)) if name=='Content-Length' else None
        fake=self.enterContext(patch.object(providers,'_request',return_value=FakeMedia(payload)))
        policy=dict(environment='cloud',max_charge_usd=0,overage_blocked=True,evidence_id='test',
                    free=sorted(worker.REQUIRED),expires=time.time()+1800,
                    limit_jobs=3,limit_bytes=10*len(payload))
        (self.root/'quota.json').write_text(json.dumps(policy))
        item=dict(id='episode', version='1',sha256=sha,asset='a',camera='C1',split='train',
                  rights=dict(process=True,public=False,training=True))
        manifest=self.root/'manifests'/'synthetic.json'
        doc=dict(items=[item],assets={'a':dict(bytes=len(payload),url='https://media.invalid/test')})
        manifest.write_text(json.dumps(doc))
        signals=dict(schema=1,sha256=sha,origin='detector',camera='C1',duration_s=4,
                     events=[dict(time_s=2,question='net',model_version='sim-1',probability=.45)])
        (self.root/'signals'/(sha+'.json')).write_text(json.dumps(signals))
        self.owner.call('/api/owner/sources',dict(locator='manifest:synthetic'))
        task,=worker.tick(self.db,self.root)['tasks']
        fake.assert_called_once()
        self.assertEqual(self.status()['counters']['processed'],1)
        self.assertEqual(self.status()['catalog']['full_matches'],0)
        self.a.call('/media/'+task,code=404)
        self.assertEqual(self.owner.call('/media/'+task+'?private=1')[4:8],b'ftyp')
        approve=dict(task_id=task,revision=0,approve=True,mask_checked=True)
        self.a.call('/api/owner/release', approve, 401)
        self.owner.call('/api/owner/release', approve, 400)
        item['rights']['public']=True
        manifest.write_text(json.dumps(doc))
        worker.sync_local(self.db,self.root)
        self.owner.call('/api/owner/release', dict(approve,mask_checked=False), 400)
        self.owner.call('/api/owner/release', approve)
        self.owner.call('/api/owner/release', approve, 409)
        self.assertEqual(self.a.call('/media/'+task,Range='bytes=4-7',code=206),b'ftyp')
        received=self.a.call('/api/task')['task']
        self.assertEqual((received['question'],received['media_times'][received['reference_frame']]),
                         ('net',2))
        self.assertNotIn('prediction',received)
        for answer in ('yes','no','yes'):
            browser=Browser(self.httpd)
            browser.call('/api/task')
            browser.call('/api/answer',dict(task_id=task,answer=answer))
        self.assertEqual(self.status()['counters']['disputed_tasks'],1)
        verdict=self.owner.call('/api/owner/adjudicate',dict(task_id=task,answer='yes'))
        self.assertEqual(self.status()['counters']['confirmed_corrections'],1)
        for p,split,answer in ((.15,'train','no'),(.2,'val','no'),(.43,'val','yes')):
            self.owner.call('/api/owner/adjudicate',dict(task_id=self.example(p,split),answer=answer))
        self.assertEqual(worker.tick(self.db,self.root)['status'],'idle')
        run=self.status()['experiments']['runs'][0]
        self.assertIn(verdict['label_id'],run['comparisons'][0]['correction_label_ids'])
        self.assertEqual(run['comparisons'][0]['decision'],'review_required')
        self.assertEqual(self.status()['counters']['used_train_labels'],2)
        self.assertFalse(run['promoted'])
        self.owner.call('/api/owner/release',dict(task_id=task,approve=False,revision=1))
        self.a.call('/media/'+task,code=404)
        self.owner.call('/api/owner/release',dict(approve,revision=2))
        item['rights']['public']=False
        item['rights']['training']=False
        manifest.write_text(json.dumps(doc))
        (self.root/'quota.json').unlink()
        self.assertEqual(worker.tick(self.db,self.root)['status'],'waiting')
        self.a.call('/media/'+task,code=404)
        self.assertEqual(self.status()['counters']['used_train_labels'],0)
        self.assertEqual(self.status()['experiments']['status'],'stale')
        fake.assert_called_once()

    def test_twin_signals_bound_to_camera_and_content(self):
        path=Path(__file__).parents[1]/'benchmark/twin/results/continuity-28/game28.refined.pred.json'
        report=json.loads(path.read_bytes())
        sha=catalog.uid('example')
        doc=events.twin_events(report,'C1',sha,'twin')
        self.assertEqual(doc['events'][0],dict(time_s=9.74,question='serve',model_version='twin'))
        self.assertTrue(any(r['question']=='net' for r in doc['events']))
        self.assertNotIn('winner',json.dumps(doc))
        self.assertNotIn('probability',json.dumps(doc))
        (self.root/'signals'/(sha+'.json')).write_text(json.dumps(doc))
        self.assertEqual(events.load(self.root,dict(sha=sha,camera='C1'),258),doc['events'])
        with self.assertRaises(ValueError):
            events.load(self.root,dict(sha=sha,camera='C2'),258)
        with self.assertRaises(ValueError):
            events.load(self.root,dict(sha=sha,camera='C1'),157)

    def test_edit_dispute_adjudication_export_experiment_and_revocation(self):
        tid = self.example(public=True)
        task = self.a.call('/api/task')['task']
        self.assertNotIn('prediction', task)
        self.assertNotIn('model_version', task)
        self.assertNotIn('summary', task)
        vote = dict(task_id=tid, answer='no', revision=0)
        self.a.call('/api/answer', vote)
        self.a.call('/api/answer', vote)
        for option in ('no', 'yes'):
            b = Browser(self.httpd)
            self.assertIsNone(b.call('/api/task?id='+tid)['task']['mine'])
            b.call('/api/answer', dict(vote, answer=option))
        self.assertEqual(self.status()['reviews']['states'], {'disagreement':1})
        edit = dict(vote, answer='yes', revision=1)
        self.assertEqual(self.a.call('/api/answer', edit)['task']['mine']['revision'], 2)
        self.a.call('/api/answer', vote, 409)
        stats = self.status()['reviews']
        self.assertEqual((stats['answers'],stats['revisions'],stats['train_labels']), (3,4,0))
        self.a.call('/api/owner/adjudicate', edit, 401)
        decision = self.owner.call('/api/owner/adjudicate', dict(edit,revision=0))
        self.assertEqual(self.owner.call('/api/owner/dataset', {})['labels'][0]['label_id'],
                         decision['label_id'])
        self.assertEqual(self.owner.call('/api/owner/experiment', {})['status'], 'blocked')
        for p, split, label in ((.15,'train','no'),(.2,'val','no'),(.43,'val','yes')):
            self.owner.call('/api/owner/adjudicate',
                            dict(task_id=self.example(p,split), answer=label))
        run = self.owner.call('/api/owner/experiment', {})
        self.assertEqual(run['status'], 'completed')
        self.assertFalse(run['promoted'])
        self.assertEqual(run['comparisons'][0]['decision'], 'review_required')
        self.assertIn(decision['label_id'], [r['label_id'] for r in run['train']])
        self.assertEqual(self.owner.call('/api/owner/experiment', {})['run_id'], run['run_id'])
        self.a.call('/api/answer', dict(vote,revision=2,answer='unclear'))
        self.assertEqual(self.status()['experiments']['status'], 'stale')
        self.assertIn(run['dataset_version'], self.status()['reviews']['stale_versions'])
        self.assertEqual(len(self.a.call('/api/task?id='+tid)['task']['history']), 3)
