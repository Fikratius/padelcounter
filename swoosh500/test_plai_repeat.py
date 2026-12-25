"""Run the durable series controller without any provider credentials or network."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from swoosh500 import plai_repeat as r


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('platform.system', return_value='Linux'))
        self.enterContext(patch.dict(os.environ, SWOOSH_CLOUD_WORKER='1'))
        expiration = time.time()+3600
        (self.root/'quota.json').write_text(json.dumps(dict(environment='cloud',max_charge_usd=0,
             overage_blocked=True,evidence_id='fixture',free=sorted(r.worker.REQUIRED),expires=expiration,
             limit_jobs=10,limit_bytes=10000)))
        self.rules = dict(process=True,training=True,quota_verified=True,overage_blocked=True,provider='kaggle',
                          source='456242152',videoSha256=r.cycle.KNOWN['456242152'],camera_reviewed=True,
                          poseSha256='f'*64,max_charge_usd=0,evidence_id='test',expires=expiration,
                          through_s=180,reserved_bytes=100)
        self.trainer = SimpleNamespace(PREFIX={'plai-456242152':60},V3_SHA='0'*64,
                            EVAL_SHA={'plai-456242234':'1'*64,'plai-456242455':'2'*64})
        self.request = r.cycle.plan(self.trainer,self.rules['source'],self.rules['videoSha256'])
        self.job = r.cycle.name(self.request)
        self.enterContext(patch.object(r.shutil,'which',return_value='/bin/kaggle'))
        self.enterContext(patch.object(r.importlib.util,'find_spec',return_value=True))
        self.cli = self.enterContext(patch.object(subprocess,'run',return_value=SimpleNamespace(
                    returncode=0, stdout=b'KernelWorkerStatus.QUEUED')))
        self.enterContext(patch('socket.socket',side_effect=AssertionError('no network')))

    def run_once(self):
        return r.advance(self.root,self.trainer,self.rules,500)

    def publish(self,q,regression=False):
        name = r.cycle.name(q)
        out = self.root/'steps'/name
        out.mkdir(parents=True)
        blob = name.encode()
        sha = hashlib.sha256(blob).hexdigest()
        (out/'candidate.pt').write_bytes(blob)
        before = {k:dict(n=4,tp=2,tn=2,fp=0,fn=0,f1=1.,brier=.01) for k in self.trainer.EVAL_SHA}
        after = {k:dict(n=4,tp=1,tn=2,fp=0,fn=1,f1=2/3,brier=.2) for k in before} if regression else before
        marker = self.root/(name+'.submitted')
        if not marker.exists():
            marker.write_text('3'*64)
        rec = dict(sourceSha256=marker.read_text().strip(),schema=r.cycle.SCHEMA,id=name,request=q,poseSha256=self.rules['poseSha256'],
                   candidateSha256=sha,parentSha256=q['parentSha256'],trainingPerformed=True,synthetic=False,
                   scoreEligible=False,productionEligible=False,baselineV3=before,before=before,after=after)
        report = dict(schema='swoosh-plai-modal-check-v1',candidateSha256=sha,baselineSha256=self.trainer.V3_SHA,
                      trainingPerformed=False,scoreEligible=False,productionEligible=False,threshold=.5,
                      sources={k[5:]:dict(sha256=v,candidate=after[k],baselineV3=before[k])
                               for k,v in self.trainer.EVAL_SHA.items()})
        (out/'receipt.json').write_text(json.dumps(rec))
        (out/'modal.json').write_text(json.dumps(report))
        return rec,report

    def test_lost_response_and_revocation(self):
        self.cli.side_effect = subprocess.TimeoutExpired('kaggle',120)
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_once()
        self.cli.side_effect = None
        self.assertEqual(self.run_once()['status'],'queued')
        self.cli.return_value.stdout = b'complete or failed'
        self.assertEqual(self.run_once()['status'],'unknown')
        self.rules['training'] = False
        with self.assertRaises(ValueError):
            self.run_once()
        self.assertEqual([x.args[0][2] for x in self.cli.call_args_list],['push','status','status'])

    def test_two_segments_once_each(self):
        self.assertEqual(self.run_once()['job'],self.job)
        self.cli.return_value.stdout = b'KernelWorkerStatus.COMPLETE'
        original = r.handoff.run
        def complete(job,root,out):
            if not out.exists():
                self.assertEqual(job,self.job)
                self.first,self.report = self.publish(self.request)
            return original(job,root,out)
        with patch.object(r.handoff,'run',side_effect=complete):
            second = self.run_once()
        self.assertEqual((second['start'],second['status']),(120,'submitted'))
        next_request = r.cycle.plan(self.trainer,'456242152',self.rules['videoSha256'],self.first,self.report)
        self.assertEqual(second['job'],r.cycle.name(next_request))
        self.publish(next_request)
        for _ in range(2):
            result = self.run_once()
            self.assertEqual((result['status'],result['completed'],result['nextStart']),('series_complete',2,180))
            self.assertFalse(result['scoreEligible'])
        self.assertEqual([x.args[0][2] for x in self.cli.call_args_list],['push','status','push'])
        (self.root/'steps'/self.job/'candidate.pt').write_bytes(b'edited')
        with self.assertRaisesRegex(ValueError,'SHA256'):
            self.run_once()

    def test_regression_stops_next_job(self):
        self.publish(self.request,regression=True)
        with self.assertRaisesRegex(ValueError,'regressed'):
            self.run_once()
        self.cli.assert_not_called()

    def test_invalid_bound(self):
        for step in (60,100,600,True):
            self.rules['through_s'] = step
            with self.assertRaisesRegex(ValueError,'series bound'):
                self.run_once()
        self.cli.assert_not_called()


if __name__=='__main__':
    unittest.main()
