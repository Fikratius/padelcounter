"""Temporary synthetic format and continuation tests. No PLAI video is used."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location('plai_resume', Path(__file__).with_name('resume.py'))
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def sample(root, match, ticks, seed, **changes):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(ticks)
    npz = root / 'candidates.npz'
    np.savez_compressed(npz, patches=rng.integers(0, 256, (n, 3, 16, 16), dtype=np.uint8),
                        xy=rng.random((n, 2), dtype=np.float32),
                        index=np.array(ticks, np.int32)*4, y=np.arange(n, dtype=np.uint8) % 2)
    meta = dict(match_id='plai-456242'+match, sha256=training.digest(npz.read_bytes()),
                positives=n//2, negatives=n-n//2, excluded=0, physicalCapture=False,
                independentGroundTruth=False, trainingEligible=False, synthetic=True,
                source='reconstructed_virtual_pixels')
    meta.update(changes)
    (root / 'manifest.json').write_text(json.dumps(meta))
    return root


class Checks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / 'data'
        sample(self.data / 'train', '219', [1, 2, 2999, 3000, 3001, 3002, 3003], 1)
        sample(self.data / 'holdout', '455', [3, 4, 5, 6], 2)

    def fresh(self, label, seed, **changes):
        kwargs = dict(match_id='new-'+label, group_id='group-'+label,
                      split='train' if label == 'a' else 'validation',
                      rights={'process': True, 'training': True},
                      video_sha256=training.digest(label.encode()))
        kwargs.update(changes)
        return sample(self.root / 'new' / label, '998', [seed, seed+1, seed+2, seed+3], seed, **kwargs)

    def test_checked_bindings_reach_trainer(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        try:
            from benchmark.plai_input.binding import SCHEMA, bind, digest
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for n, split in enumerate(('train', 'validation')):
                video = folder / (split+'.mp4')
                video.write_bytes(split.encode())
                intake = folder / (split+'-intake.json')
                intake.write_text(json.dumps(dict(schema=SCHEMA,files=[
                    dict(status='visual_review',sha256=digest(video))])))
                plan = folder / (split+'-plan.json')
                plan.write_text(json.dumps(dict(match_id=split,group_id=split,split=split,
                    video_sha256=digest(video),reviewed=True,rights=dict(process=True,training=True))))
                job = bind(video,folder/split,intake,plan,split)
                job.finish(sample(folder/split/'pseudo','998',[0,1,2,3],20+n,match_id=split))
            result = training.run([folder],None,new_matches=True,check=True)
            self.assertEqual(result['data']['groupSplit'],{'train':'train','validation':'validation'})
            self.assertTrue(result['synthetic'])
            self.assertFalse(result['trainingPerformed'])

    def test_new_matches(self):
        a, b = self.fresh('a', 10), self.fresh('b', 11)
        c = self.fresh('c', 12, group_id='group-a', split='train')
        result = training.run([a, b, c], self.root / 'model', new_matches=True)
        self.assertEqual(result['data']['trainRows'], 8)
        self.assertEqual(result['data']['evaluation'], ['new-b'])
        self.assertTrue(result['synthetic'])
        self.assertFalse(result['scoreEligible'])
        with self.assertRaisesRegex(ValueError, 'separate train'):
            training.new_dataset([a, c])
        with self.assertRaisesRegex(ValueError, 'legacy'):
            training.run([a, b], None, new_matches=True, reuse=True, check=True)

    def test_new_match_refusals(self):
        a = self.fresh('a', 10)
        for args, error in [
                ({'group_id': 'Group-A'}, 'crosses splits'),
                ({'video_sha256': training.digest(b'a')}, 'duplicate original'),
                ({'video_sha256': None}, 'video SHA256'),
                ({'group_id': ''}, 'invalid group'),
                ({'rights': {'training': True}}, 'permission'),
                ({'rights': {'process': True, 'training': False}}, 'permission'),
                ({'split': 'test'}, 'explicit train'),
                ({'match_id': 'new-a'}, 'repeated recording')]:
            with self.assertRaisesRegex(ValueError, error):
                training.new_dataset([a, self.fresh('b', 11, **args)])
        for old in set(training.PREFIX) | training.EVAL | training.RESERVED:
            with self.assertRaisesRegex(ValueError, 'historical PLAI'):
                training.new_dataset([a, self.fresh('b', 11, match_id=old)])

    def test_repacked_crops_cannot_cross_splits(self):
        a, b = self.fresh('a', 10), self.fresh('b', 10)
        # Same pixels, different clocks, matching new digest.
        path = b / 'candidates.npz'
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays['index'] += 4
        np.savez_compressed(path, **arrays)
        manifest = b / 'manifest.json'
        meta = json.loads(manifest.read_text())
        meta['sha256'] = training.digest(path.read_bytes())
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'identical crop'):
            training.new_dataset([a, b])

    def test_short_prefix_duplicate_and_offset(self):
        sample(self.data / 'short', '219', [1, 2, 3, 4, 5, 6, 7, 8], 3)
        sample(self.data / 'reserved', '190', [1, 2], 4)
        extra = sample(self.root / 'extra', '219', [0, 1], 5, start_frame=3100)
        (_, y), evaluation, info = training.dataset([self.data, self.data], [extra])
        self.assertEqual(info['training'], {'plai-456242219': 6})
        self.assertEqual(len(y), 6)
        self.assertEqual(list(evaluation), ['plai-456242455'])
        self.assertEqual(training.dataset([self.data], reuse=True)[2]['trainRows'], 7)

    def test_reserved_sources_and_overlap(self):
        for match in ('234', '455', '190', '681', '999'):
            extra = sample(self.root / match, match, [1, 2], 3)
            with self.assertRaisesRegex(ValueError, 'forbidden'):
                training.dataset([self.data], [extra])
        extra = sample(self.root / 'overlap', '219', [1, 2], 4, start_frame=3001)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            training.dataset([self.data], [extra])

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, 'no candidates'):
            training.dataset([self.root / 'empty'])
        with self.assertRaisesRegex(ValueError, 'missing evaluation'):
            training.dataset([self.data / 'train'])
        with self.assertRaisesRegex(ValueError, 'no training'):
            training.dataset([self.data / 'holdout'])
        sample(self.data / 'bad', '219', [1, 2], 9, positives=3)
        with self.assertRaisesRegex(ValueError, 'count'):
            training.dataset([self.data])
        sample(self.data / 'bad', '219', [1, 2], 9, sha256='0'*64)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            training.dataset([self.data])

    def test_block_eval_changes_and_aliases(self):
        sample(self.data / 'holdout', '455', [3, 4, 5, 6], 2, synthetic=False)
        with self.assertRaisesRegex(ValueError, 'modified evaluation'):
            training.dataset([self.data])
        sample(self.data / 'holdout', '455', [3, 4, 5, 6], 2, group_id='plai-456242219')
        with self.assertRaisesRegex(ValueError, 'across sources'):
            training.dataset([self.data])
        extra = sample(self.root / 'long', '219', [1, 2, 2999, 3000, 3001, 3002, 3003], 1,
                       start_frame=5000)
        with self.assertRaisesRegex(ValueError, 'conflicting offsets'):
            training.dataset([self.data / 'train'], [extra])

    def test_synthetic_resume_is_reproducible(self):
        checked = training.run([self.data], None, check=True)
        self.assertFalse(checked['trainingPerformed'])
        first = self.root / 'first'
        training.run([self.data], first)
        result = training.run([self.data], self.root / 'second', resume=first)
        both = training.run([self.data], self.root / 'both', epochs=2)
        self.assertEqual(result['after'], both['after'])
        self.assertTrue(result['data']['synthetic'])
        self.assertFalse(result['scoreEligible'])
        a, b = (training.load_weights(self.root / d / r['file'], r['sha256'])
                for d, r in [('second', result), ('both', both)])
        self.assertTrue(a['optimizer']['state'])
        self.assertEqual(a['step'], 2)
        self.assertTrue(all(torch.equal(w, b['model'][k]) for k, w in a['model'].items()))
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            training.run([self.data], None, resume=first, reuse=True, check=True)


if __name__ == '__main__':
    unittest.main()
