"""Local-only provider doubles with temporary SQLite quota state."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from swoosh500 import plai_handoff as h


class Handoff(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / 'handoff'
        self.enterContext(patch.dict(os.environ, SWOOSH_CLOUD_WORKER='1'))
        self.enterContext(patch('platform.system', return_value='Linux'))
        self.quota = dict(environment='cloud', max_charge_usd=0, overage_blocked=True,
                          evidence_id='fixture', free=sorted(h.worker.REQUIRED),
                          expires=time.time()+600, limit_jobs=2,
                          limit_bytes=h.TRANSFER+h.audit.RESERVATION)
        self.allow()
        self.data = b'fixture-weights'
        self.sha = hashlib.sha256(self.data).hexdigest()
        controls = {'plai-456242234': 'a'*64, 'plai-456242455': 'b'*64}
        request = dict(schema=h.cycle.SCHEMA, source='456242152', start=60, controls=controls)
        self.job = h.cycle.name(request)
        self.receipt = dict(schema=h.cycle.SCHEMA, id=self.job, request=request,
                            trainingPerformed=True, synthetic=False, scoreEligible=False,
                            productionEligible=False, candidateSha256=self.sha)
        self.result = dict(schema='swoosh-plai-modal-check-v1', candidateSha256=self.sha,
                           threshold=.5, scoreEligible=False, productionEligible=False,
                           trainingPerformed=False,
                           sources={k[5:]: dict(sha256=v) for k, v in controls.items()})
        sdk = MagicMock()
        self.enterContext(patch.dict(sys.modules, modal=sdk))
        self.volume = sdk.Volume.from_name.return_value
        self.names = [SimpleNamespace(path='/shadow-audit/'+f) for f in
                      (h.audit.BASELINE, '456242234.npz', '456242455.npz')]
        self.volume.listdir.return_value = self.names
        self.batch = self.volume.batch_upload.return_value.__enter__.return_value
        self.enterContext(patch.object(h.shutil, 'which', return_value='/bin/kaggle'))
        self.fetch = self.enterContext(patch.object(subprocess, 'run', side_effect=self.download))
        self.launch = self.enterContext(patch.object(h.audit, '_launch', return_value=self.result))

    def allow(self, **changes):
        (self.root / 'quota.json').write_text(json.dumps(self.quota | changes))

    def download(self, cmd, **kwargs):
        dest = Path(cmd[5])
        self.assertEqual(cmd, ['/bin/kaggle', 'kernels', 'output', 'filippgezalov/'+self.job,
                               '--path', str(dest), '--file-pattern', r'^(candidate\.pt|receipt\.json)$'])
        (dest / (self.job+'.log')).write_bytes(b'ignored log')
        (dest / 'candidate.pt').write_bytes(self.data)
        (dest / 'receipt.json').write_text(json.dumps(self.receipt))
        return SimpleNamespace(returncode=0)

    def handoff(self):
        return h.run(self.job, self.root, self.out)

    def test_one_checkpoint_only_and_completed_retry(self):
        self.assertEqual(self.handoff(), self.result)
        self.volume.batch_upload.assert_called_once_with(force=False)
        data, remote = self.batch.put_file.call_args.args
        self.assertEqual((data.getvalue(), remote), (self.data, '/shadow-audit/'+self.sha+'.pt'))
        self.assertEqual(self.launch.call_args.args[1:3], (self.sha+'.pt', self.sha))
        self.assertEqual(json.loads((self.out / 'modal.json').read_text()), self.result)
        self.assertEqual(self.handoff(), self.result)
        self.fetch.assert_called_once()
        self.launch.assert_called_once()
        self.volume.listdir.assert_called_once()

    def test_restart_after_interruption(self):
        self.allow(limit_jobs=4, limit_bytes=2*self.quota['limit_bytes'])
        self.launch.side_effect = [TimeoutError(), self.result]
        with self.assertRaises(TimeoutError):
            self.handoff()
        self.assertFalse((self.out / 'modal.json').exists())
        self.names.append(SimpleNamespace(path=self.sha+'.pt'))
        self.assertEqual(self.handoff(), self.result)
        self.fetch.assert_called_once()
        self.batch.put_file.assert_called_once()

    def test_blocked_before_provider(self):
        with self.assertRaises(ValueError):
            h.run(self.job+'/other', self.root, self.out)
        for opts in (dict(overage_blocked=False), dict(expires=time.time()+10),
                     dict(limit_jobs=1), dict(limit_bytes=self.quota['limit_bytes']-1)):
            self.allow(**opts)
            with self.assertRaises(PermissionError):
                self.handoff()
        self.fetch.assert_not_called()
        self.volume.listdir.assert_not_called()

    def test_bad_receipt_or_digest_never_uploaded(self):
        self.allow(limit_jobs=20, limit_bytes=10*self.quota['limit_bytes'])
        reference = self.receipt
        for changes in (dict(id='another'), dict(request=reference['request'] | dict(start=120)),
                        dict(synthetic=True), dict(trainingPerformed=False), dict(scoreEligible=True),
                        dict(productionEligible=True), dict(candidateSha256='0'*64)):
            self.receipt = reference | changes
            with self.assertRaises(ValueError):
                self.handoff()
            self.assertFalse(self.out.exists())
        self.batch.put_file.assert_not_called()
        self.launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
