"""Synthetic fixtures only. No provider operations and no persisted test weights."""
from contextlib import ExitStack
import copy
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from swoosh500 import plai_cycle as c


class TestPreview(unittest.TestCase):
    def test_without_installed_packages(self):
        # -S omits site-packages, including NumPy, PyTorch and provider SDKs.
        cli = [sys.executable, '-B', '-S', '-m', 'swoosh500.plai_cycle']
        plan = json.loads(subprocess.check_output(cli, cwd=c.ROOT))
        self.assertFalse(plan['submitted'])
        self.assertEqual((plan['request']['start'], plan['request']['end']), (60, 120))
        self.assertEqual(plan['request']['parentSha256'],
                         c.digest(c.ROOT/'research/plai-cloud-dec24/extended-learning/v3/v3-shadow-ball.pt'))
        self.assertEqual(set(plan['request']['controls']), {'plai-456242234', 'plai-456242455'})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'preview'
            status = json.loads(subprocess.check_output([*cli, '--out', str(out)], cwd=c.ROOT))
            self.assertEqual(plan['requestSha256'], status['requestSha256'])
            self.assertFalse(status['ready'] or status['submitted'])
            metadata = json.loads((out/'kernel-metadata.json').read_bytes())
            self.assertTrue(metadata['is_private'])
            self.assertFalse(metadata['enable_gpu'] or metadata['enable_tpu'] or metadata['enable_internet'])
            with self.assertRaisesRegex(PermissionError, 'preview only'):
                runpy.run_path(str(out/'run.py'), run_name='__main__')

    def test_preview_preserves_source_and_split_validation(self):
        metadata = c.preview_metadata()
        for key in metadata.EVAL_SHA:
            with self.assertRaisesRegex(ValueError, 'not a V3 training video'):
                c.plan(metadata, key[5:], 'a'*64)
        with self.assertRaisesRegex(ValueError, 'unverified original'):
            c.plan(metadata, '456242152', 'f'*64)

    def test_preview_fails_closed_on_missing_or_dynamic_values(self):
        for data in (b'', b"V3_SHA = str(12)", b"PREFIX = {}\nPREFIX = {}"):
            with patch.object(Path, 'read_bytes', return_value=data):
                with self.assertRaises(ValueError):
                    c.preview_metadata()


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU torch')
class TestCycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trainer = c._trainer()
        self.source = '456242152'
        self.input = self.root/'in'
        self.input.mkdir()
        self.video = self.input/(c.VK+self.source+'.mp4')
        self.video.write_bytes(b'not a real recording')
        self.sha = c.digest(self.video)
        self.pose = self.input/'pose.json'
        self.pose.write_bytes(b'{}')
        self.ctx = ExitStack()
        self.addCleanup(self.ctx.close)
        self.ctx.enter_context(patch.dict(c.KNOWN,{self.source:self.sha}))
        self.ctx.enter_context(patch.object(c,'_trainer',return_value=self.trainer))
        self.request = c.plan(self.trainer,self.source,self.sha)

    def permit(self, request):
        return dict(requestSha256=c.fingerprint(request),camera_reviewed=True,provider='kaggle',
                    poseSha256=c.digest(self.pose),process=True,training=True,quota_verified=True,
                    expires=time.time()+1800,evidence_id='test',max_charge_usd=0,overage_blocked=True)

    def test_split_and_cutoff(self):
        for key, value in vars(c.preview_metadata()).items():
            self.assertEqual(value, getattr(self.trainer, key))
        for key in self.trainer.PREFIX:
            ident = key[5:]
            q = c.plan(self.trainer,ident,self.sha)
            self.assertEqual(q['start'],self.trainer.PREFIX[key])
            self.assertEqual(q['end']-q['start'],60)
        for key in self.trainer.RESERVED | self.trainer.EVAL:
            with self.assertRaises(ValueError):
                c.plan(self.trainer,key[5:],self.sha)
        with self.assertRaises(ValueError):
            c.plan(self.trainer,self.source,'a'*64)
        with self.assertRaises(ValueError):
            c.plan(self.trainer,self.source,self.sha,seconds=119)

    def test_closed_preview(self):
        dest = self.root/'preview'
        status = c.build(dest,self.request,None)
        self.assertFalse(status['ready'] or status['submitted'])
        md = json.loads((dest/'kernel-metadata.json').read_text())
        self.assertTrue(md['is_private'])
        self.assertFalse(md['enable_gpu'] or md['enable_internet'])
        with self.assertRaises(PermissionError):
            runpy.run_path(str(dest/md['code_file']),run_name='__main__')

    def test_offline_dependency_never_enables_internet(self):
        target = self.root/'offline'
        wheel = dict(dataset='filippgezalov/private-wheel',filename='av-16.1.0-cp312.whl',sha256='d'*64)
        permit = dict(self.permit(self.request),av_wheel=wheel)
        c.build(target,self.request,permit)
        md = json.loads((target/'kernel-metadata.json').read_text())
        self.assertEqual(md['dataset_sources'],[wheel['dataset']])
        self.assertFalse(md['enable_internet'])
        loaded = runpy.run_path(str(target/'run.py'))
        self.assertEqual(loaded['PERMIT']['av_wheel'],wheel)
        self.assertNotEqual(loaded['PERMIT']['evidence_id'],permit['evidence_id'])
        (self.input/wheel['filename']).write_bytes(b'wrong wheel')
        with self.assertRaisesRegex(ValueError,'wheel SHA256'):
            c.runtime(self.input,self.root,wheel)
        wheel['filename'] = '../bad.whl'
        with self.assertRaisesRegex(ValueError,'invalid private wheel'):
            c.build(self.root/'bad',self.request,permit)

    def test_no_grant_no_action(self):
        for invalid in [dict(process=False),dict(training=False),dict(expires=time.time()-1),
                        dict(overage_blocked=False),dict(max_charge_usd=1),dict(camera_reviewed=False),
                        dict(requestSha256='f'*64),dict(provider='modal')]:
            permit = dict(self.permit(self.request),**invalid)
            with self.assertRaises(ValueError):
                c.run_step(self.input,self.root/'out',self.request,permit)
            self.assertFalse((self.root/'out').exists())

    def test_duplicate_source(self):
        other = self.input/'alias'
        other.mkdir()
        (other/self.video.name).write_bytes(self.video.read_bytes())
        with self.assertRaisesRegex(ValueError,'exactly one'):
            c.run_step(self.input,self.root/'out',self.request,self.permit(self.request))

    def test_modal_confirmation_required(self):
        r = self.request
        counts = dict(n=20,tp=9,tn=9,fp=1,fn=1,f1=.90,brier=.02)
        controls = {k:dict(counts) for k in r['controls']}
        previous = dict(id=c.name(r),schema=c.SCHEMA,request=r,scoreEligible=False,
                        productionEligible=False,trainingPerformed=True,synthetic=False,poseSha256=c.digest(self.pose),
                        candidateSha256='a'*64,before=controls,after=controls,baselineV3=controls)
        modal = dict(schema='swoosh-plai-modal-check-v1',candidateSha256='a'*64,
                     baselineSha256=self.trainer.V3_SHA,threshold=.5,trainingPerformed=False,
                     scoreEligible=False,productionEligible=False,sources={
                         k[5:]:dict(sha256=v,candidate=dict(counts),baselineV3=dict(counts))
                         for k,v in r['controls'].items()})
        p = c.plan(self.trainer,self.source,self.sha,previous,modal)
        self.assertEqual((p['start'],p['end'],p['parentSha256']),(120,180,'a'*64))
        self.assertEqual(p['previous'],[previous['id']])
        with self.assertRaises(ValueError):
            c.plan(self.trainer,self.source,self.sha,previous)
        bad = copy.deepcopy(modal)
        bad['sources']['456242234']['candidate']['fp'] += 1
        for changed in (bad,dict(modal,candidateSha256='b'*64)):
            with self.assertRaises(ValueError):
                c.plan(self.trainer,self.source,self.sha,previous,changed)
        with self.assertRaisesRegex(ValueError,'regressed'):
            c.plan(self.trainer,self.source,self.sha,
                   dict(previous,before={k:dict(counts,f1=.95) for k in controls}),modal)

    def test_real_optimizer_on_two_temporary_fixture_batches(self):
        # Synthetic inputs are only allowed in isolated trainer tests.
        script = c.ROOT/c.TRAINER
        spec = importlib.util.spec_from_file_location('fixture',script.with_name('test_resume.py'))
        fixtures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixtures)
        hold = fixtures.sample(self.root/'control','455',[1,2,3,4],12)
        a = fixtures.sample(self.root/'a','152',[3001,3002,3003,3004],11)
        b = fixtures.sample(self.root/'b','152',[6001,6002,6003,6004],21)
        v1 = self.trainer.run([hold],self.root/'first',extra=[a])
        parent = self.root/'first'/v1['file'],v1['sha256']
        v2 = self.trainer.run([hold],self.root/'second',extra=[b],parent_checkpoint=parent)
        self.assertEqual(v1['after'],v2['before'])
        self.assertEqual(v2['parentSha256'],v1['sha256'])
        self.assertTrue(v1['synthetic'] and v2['synthetic'])
        with self.assertRaisesRegex(ValueError,'incompatible'):
            self.trainer.run([hold],self.root/'repeat',extra=[a],parent_checkpoint=parent)
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):
            self.trainer.run([hold],self.root/'forged',extra=[b],parent_checkpoint=(parent[0],'0'*64))


if __name__ == '__main__':
    unittest.main()
