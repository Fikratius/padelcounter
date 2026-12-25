"""Offline fixtures only. No cloud SDK, credentials or private exports required."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from swoosh500 import plai_modal_check as check


class Guards(unittest.TestCase):
    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(check, '_launch') as launch:
            root = Path(directory)
            with self.assertRaisesRegex(PermissionError, 'quota_unverified'):
                check.run(root, 'a.pt', '0' * 64)
            for name, sha in [('../a.pt', '0'*64), ('a.mp4', '0'*64), ('a.pt', 'bad')]:
                with self.assertRaises(ValueError):
                    check.run(root, name, sha)
            launch.assert_not_called()

    @patch.dict(os.environ, SWOOSH_CLOUD_WORKER='1')
    @patch.dict(sys.modules, modal=object())
    @patch('platform.system', return_value='Linux')
    def test_reservation_and_result(self, _):
        from swoosh500 import worker
        with tempfile.TemporaryDirectory() as directory, patch.object(check, '_launch') as launch:
            root = Path(directory)
            policy = dict(environment='cloud', max_charge_usd=0, overage_blocked=True,
                          evidence_id='synthetic', free=sorted(worker.REQUIRED),
                          expires=time.time()+600, limit_jobs=1, limit_bytes=check.RESERVATION)
            dest = root / 'result.json'
            args = ['--quota-dir', directory, '--candidate', 'a.pt', '--sha256', '0'*64,
                    '--result', str(dest)]
            for settings in [dict(overage_blocked=False), dict(expires=time.time()+90),
                             dict(limit_bytes=check.RESERVATION-1)]:
                (root / 'quota.json').write_text(json.dumps(policy | settings))
                with self.assertRaises(PermissionError):
                    check.run(root, 'a.pt', '0' * 64)
                launch.assert_not_called()
            (root / 'quota.json').write_text(json.dumps(policy))
            launch.return_value = dict(schema='swoosh-plai-modal-check-v1', candidateSha256='0'*64)
            with redirect_stdout(io.StringIO()):
                check.main(args)
            self.assertEqual(json.loads(dest.read_text()), launch.return_value)
            with self.assertRaisesRegex(PermissionError, 'quota_exhausted'):
                check.run(root, 'a.pt', '0'*64)
            launch.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                     'requires local torch and numpy')
class Inference(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.t = check._trainer()
        trainer = patch.object(check, '_trainer', return_value=self.t)
        trainer.start()
        self.addCleanup(trainer.stop)
        (self.root / check.BASELINE).write_bytes(self.t.V3.read_bytes())
        for i, key in enumerate(self.t.EVAL_SHA):
            self.export(key, [1, 0, i])
        self.key = next(iter(self.t.EVAL_SHA))

    def export(self, key, labels):
        import numpy as np
        n = len(labels)
        path = self.root / (key.split('-')[-1] + '.npz')
        np.savez_compressed(path, patches=np.zeros((n, 3, 16, 16), np.uint8),
                            index=np.arange(n, dtype=np.int32), xy=np.ones((n, 2), np.float32),
                            y=np.asarray(labels, np.uint8))
        self.t.EVAL_SHA[key] = self.t.digest(path.read_bytes())
        return path

    def test_baseline_and_threshold_inclusive(self):
        out = check.validate(self.root, check.BASELINE, self.t.V3_SHA)
        self.assertFalse(out['trainingPerformed'] or out['scoreEligible'] or out['productionEligible'])
        self.assertTrue(out['experimental'])
        self.assertTrue(all(s['deltaF1'] == 0 for s in out['sources'].values()))
        state = self.t.load_weights(self.t.V3, self.t.V3_SHA)
        for p in state['model'].values():
            p.zero_()  # logits 0 -> p=.5, classified positive
        candidate = self.root / 'epoch-0001.pt'
        self.t.torch.save(dict(state, v3Sha256=self.t.V3_SHA, synthetic=False), candidate)
        sha = self.t.digest(candidate.read_bytes())
        out = check.validate(self.root, candidate.name, sha)
        self.assertEqual(out['candidateSha256'], sha)
        for i, key in enumerate(self.t.EVAL_SHA):
            source = out['sources'][key.split('-')[-1]]
            self.assertEqual(source['sha256'], self.t.EVAL_SHA[key])
            m = source['candidate']
            self.assertEqual((m['tp'], m['fp'], m['fn'], m['tn']), (1+i, 2-i, 0, 0))
            self.assertAlmostEqual(m['f1'], 2*(1+i)/(4+i))
            self.assertEqual(m['brier'], .25)
        with self.assertRaisesRegex(ValueError, 'weight SHA256'):
            check.validate(self.root, candidate.name, '1' * 64)

    def test_reject_training_overlap_and_synthetic(self):
        state = self.t.load_weights(self.t.V3, self.t.V3_SHA)
        path = self.root / 'other.pt'
        for extra in [dict(training=[self.key]), dict(synthetic=True)]:
            self.t.torch.save(state | extra, path)
            with self.assertRaises(ValueError):
                check.validate(self.root, path.name, self.t.digest(path.read_bytes()))

    def test_reject_invalid_labels_and_tampering(self):
        path = self.export(self.key, [1, 0, 2])
        with self.assertRaisesRegex(ValueError, 'binary classes'):
            check.validate(self.root, check.BASELINE, self.t.V3_SHA)
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'evaluation SHA256'):
            check.validate(self.root, check.BASELINE, self.t.V3_SHA)


if __name__ == '__main__':
    unittest.main()
