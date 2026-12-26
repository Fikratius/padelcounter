"""Private cycle regression checks. No provider, media or download required."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from benchmark.plai_flow import __main__ as flow
from benchmark.plai_review import audit
from . import plai_silent as s, plai_silent_notebook as notebook


class SilentCycle(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(s, 'log'))

    def test_daily_roster_and_pinned_cohort(self):
        self.assertEqual(hashlib.sha256(json.dumps(s.PINS, sort_keys=True).encode()).hexdigest(),
                         '86f75428dd61548d250368c2d626cd171da2a2effa1fc7b46ab61de30819654c')
        self.assertEqual(set(s.PINS), {*s.TRAIN, s.TEST})
        for day in range(15):
            fresh, cohort = s.roster(day)
            self.assertEqual(fresh, s.TRAIN[day % 5])
            self.assertEqual(cohort, s.TRAIN[:day+1] if day < 5 else (fresh, s.TRAIN[(day+1) % 5]))
            self.assertNotIn(s.TEST, cohort)
        with self.assertRaises(ValueError):
            s.roster(-1)

    def test_held_out_and_fetch_failure(self):
        with patch.object(subprocess, 'run', side_effect=[None, subprocess.TimeoutExpired('mock', 1)]) as run:
            for source in (s.TEST, '456242190', '456242681', '456242234', '456242455'):
                with self.assertRaises(ValueError):
                    s.fetch(source, self.root)
                with self.assertRaises(ValueError):
                    s.learn({source: None}, self.root)
            run.assert_not_called()
            self.assertIsNone(s.fetch(s.TRAIN[0], self.root))
            run.side_effect = None
            (self.root/(s.TRAIN[0]+'.mp4')).write_bytes(b'wrong digest')
            self.assertIsNone(s.fetch(s.TRAIN[0], self.root))

    def test_ambiguous_mount_and_outside_symlink(self):
        mount = self.root/'input'
        path = mount/'private'/(s.VK+s.TEST+'.mp4')
        path.parent.mkdir(parents=True)
        path.touch()
        self.assertEqual(s.archived(mount, s.TEST), path)
        (mount/path.name).touch()
        with self.assertRaises(ValueError):
            s.archived(mount, s.TEST)
        path.unlink()
        (mount/path.name).unlink()
        (mount/path.name).symlink_to(Path(__file__).resolve())
        with self.assertRaises(ValueError):
            s.archived(mount, s.TEST)

    def test_examples_do_not_cross_recording_boundaries(self):
        clip = np.zeros((62*6, 2))
        raw, med, n = s.learn({s.TRAIN[0]: clip, s.TRAIN[1]: clip+40}, self.root)
        self.assertEqual(n, 2*(62-2))
        self.assertEqual((med[0], med[48]), (0, 1))
        self.assertEqual((self.root/'motion.npz').read_bytes(), raw)

    def test_only_video_and_mask_before_resize(self):
        for decode in (s.motion.frames, flow.frames, audit.crops):
            with patch.object(subprocess, 'Popen') as popen:
                proc = popen.return_value.__enter__.return_value
                proc.wait.return_value = 0
                proc.stdout = io.BytesIO(bytes(2*audit.H*audit.W) if decode is audit.crops else b'')
                list(decode('mock', 1) if decode is audit.crops else decode('mock'))
                args = popen.call_args.args[0]
                self.assertEqual(args[args.index('-map')+1], '0:v:0')
                self.assertIn('-an', args)
                if decode is not audit.crops:
                    self.assertTrue(args[args.index('-vf')+1].startswith('drawbox='))

    def test_isolated_notebook_imports(self):
        payload = notebook.bundle()
        first, second = [''.join(c['source']) for c in notebook.build()['cells']]
        self.assertIn(hashlib.sha256(payload).hexdigest(), first)
        compile(first+'\n'+second, 'notebook', 'exec')
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            z.extractall(self.root)
        script = """import sys
sys.path.insert(0,'.')
from swoosh500 import plai_silent
from benchmark.plai_flow import learned, __main__ as flow
from benchmark.plai_review.audit import audit
assert flow.WEIGHTS.is_file() and flow.projection()[0].shape == (90,160)
"""
        subprocess.run([sys.executable, '-I', '-B', '-c', script], cwd=self.root, check=True)
