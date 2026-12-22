import os
import unittest
from unittest.mock import patch
from swoosh500 import provider_worker as worker

class ProviderTest(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(PermissionError):
                worker.run("modal",None,None,"/tmp/test")
    def test_common_wiring(self):
        env=dict(SWOOSH_CLOUD_WORKER="1",SUPABASE_URL="https://example.invalid",SWOOSH_STORAGE_TOKEN="fake",SWOOSH_CHECKPOINT_BUCKET="private")
        with patch.dict(os.environ,env,clear=True), patch.object(worker,"Queue") as q, patch.object(worker,"SupabaseObjects") as s, patch.object(worker,"run_batch") as r:
            worker.run("kaggle",None,None,"/tmp/test")
            q.assert_called_once_with("kaggle-01")
            self.assertEqual(set(r.call_args.args[1]), {"train","pari_evaluate","train_and_validate"})
            self.assertIs(r.call_args.args[0],q.return_value)
            self.assertEqual(r.call_args.kwargs["max_jobs"],1)
