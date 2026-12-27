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
        self.assertIn('"--native"', second)
        self.assertIn('av==19.1.0', second)
        self.assertIn('CUDA_VISIBLE_DEVICES=""', second)
        modules = {p.relative_to(notebook.ROOT).as_posix() for p in
                   (notebook.ROOT/'benchmark/plai_ball').glob('*.py')
                   if p.name not in ('__init__.py','hypotheses.py','render.py') and not p.name.startswith('test_')}
        self.assertLessEqual(modules, set(notebook.FILES))
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            self.assertFalse(any(p.endswith(('.mp4','.mov','.jpg','.npz','.png')) or
                                 '/test_' in p or p.endswith('/hypotheses.py') for p in z.namelist()))
            z.extractall(self.root)
        script = """import sys
sys.path.insert(0,'.')
from swoosh500 import plai_silent
from benchmark.plai_flow import learned, __main__ as flow
from benchmark.plai_review.audit import audit
assert flow.WEIGHTS.is_file() and flow.projection()[0].shape == (90,160)
from benchmark.plai_review.referee import review, METHODS
from benchmark.plai_review import journal
from benchmark.plai_ball import pixels
assert 'plai-rally-v1' in METHODS
assert pixels.sha(pixels.DETECTOR) == pixels.DETECTOR_SHA
assert flow.WEIGHTS.with_name('side.json').is_file()
import importlib.util
if importlib.util.find_spec('scipy'):
    from swoosh500.plai_score import process, _write
    from benchmark.plai_ball import view, rally, scorecard, partners
if all(importlib.util.find_spec(m) for m in ('av','cv2','torch','scipy')):
    from benchmark.wpt_rallies import detector, extract, rallies
    assert detector.restore(pixels.DETECTOR) is not None
    import numpy as np, pathlib
    target = pathlib.Path('private')
    digest = plai_silent.PINS[plai_silent.TEST][0]
    clip = (np.zeros((900,12,3),np.float32), np.zeros((180,90,160,3),np.uint8), [], 30)
    manifest = _write(target,clip,dict(format='golden',setsToWin=2),digest,30,('rally',),'auto',transfer=True)
    assert pixels.sha(target/'extended.json') == manifest['forecasts']['extended']['predictionSha256']
    assert pixels.sha(target/'transfer.json') == manifest['forecasts']['transfer']['predictionSha256']
    assert pixels.sha(target/'rally.json') == manifest['forecasts']['rally']['predictionSha256']
    assert pixels.sha(target/'rally.html') == manifest['viewerSha256']
"""
        subprocess.run([sys.executable, '-I', '-B', '-c', script], cwd=self.root, check=True)

    def test_local_cli_never_refreshes(self):
        with patch.object(s, 'run') as run:
            s.main(['--inputs', 'local', '--output', 'results', '--day', '0', '--native'])
            run.assert_called_once_with(Path('local'), Path('results'), 0, refresh=False, native=True)
            run.reset_mock()
            s.main(['--native'])
            self.assertTrue(run.call_args.kwargs['native'] and run.call_args.kwargs['refresh'])

    def test_native_seals_before_any_review(self):
        from benchmark.plai_review import referee
        src = self.root/'input'
        src.mkdir()
        for key in (s.TEST, s.TRAIN[0]):
            (src/(s.VK+key+'.mp4')).touch()
        test = src/(s.VK+s.TEST+'.mp4')
        x = np.arange(90*6-1) % 60
        samples = np.column_stack((40*(x<30), 24*(x<30))).astype(float)
        model = s.learned.fit({s.TRAIN[0]: samples})
        docs = [dict(method=k, boundaryModelSha256=s.learned.fingerprint(model), points=[],
                     duration=90, samples=540, cuts=[], openTail=False, projectedFromZero={},
                     overlayMasked=True, audioUsed=False) for k in ('one','two')]
        steps = []

        def process(path, folder, rules, *, transfer):
            self.assertTrue(transfer)
            self.assertEqual((path, folder, rules), (test, out/'native', dict(format='golden', setsToWin=2)))
            self.assertTrue(all((out/(d['method']+'.json')).is_file() for d in docs))
            steps.append('process')
            folder.mkdir()
            seal = s.save(dict(method='plai-rally-v1'), folder/'rally.json')
            if corrupt:
                (folder/'rally.json').write_bytes(b'changed')
            other = s.save(dict(method='plai-transfer-v1'), folder/'transfer.json')
            long = s.save(dict(method='plai-transfer-v1',stage=2),folder/'extended.json')
            return dict(forecasts=dict(rally=dict(predictionSha256=seal),transfer=dict(predictionSha256=other),
                                       extended=dict(predictionSha256=long)))

        def review(path, pairs, *, include_dim):
            self.assertTrue(include_dim)
            self.assertEqual(path, test)
            self.assertEqual(pairs,[(p,s.sha(p)) for p in [out/'native/rally.json',out/'native/transfer.json',out/'native/extended.json']])
            steps.append('review')
            return dict(scoreCertified=False)

        def legacy(path, forecasts, source):
            self.assertEqual((path,source), (test,s.TEST))
            self.assertTrue(all(s.sha(p)==seal for p,seal in forecasts.items()))
            steps.append('legacy')
            return [{},{}]

        with patch.object(s.motion,'extract',return_value=(samples,None)), \
                patch.object(s,'replay_pair',return_value=docs), \
                patch('swoosh500.plai_score.process',side_effect=process), \
                patch.object(referee,'review',side_effect=review), \
                patch.object(audit,'audit_many',side_effect=legacy):
            out, corrupt = self.root/'ok', False
            result = s.run(src,out,0,native=True)
            self.assertEqual(steps,['process','review','legacy'])
            self.assertEqual(json.loads((out/'summary.json').read_bytes())['native'], result['native'])
            self.assertEqual(result['native']['review'], dict(scoreCertified=False))
            self.assertEqual(result['native']['manifest']['forecasts']['rally']['predictionSha256'],
                             s.sha(out/'native/rally.json'))
            self.assertFalse(list(out.rglob('*.mp4')))
            steps.clear()
            out, corrupt = self.root/'tampered', True
            with self.assertRaisesRegex(ValueError,'seal mismatch'):
                s.run(src,out,0,native=True)
            self.assertEqual(steps,['process'])
