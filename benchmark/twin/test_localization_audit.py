"""Synthetic, file-local checks for the sealed Twin localization audit."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from benchmark.twin.localization_audit import audit


class LocalizationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/'rendered').mkdir()
        (self.root/'pixels').mkdir()
        self.meta = dict(width=1280, height=800, fps=50, mount=1, count=3,
                         cameras=[dict(name='C'+str(i+1)) for i in range(4)],
                         synthetic=True, physicalCapture=False)
        self.dump('pixels/video.json', self.meta)
        # Only the first projection is at the 40% visibility boundary.
        visible = [637, 400, 3, .4, 'partial']
        large = [640, 390, 20, .9, 'visible']
        hidden = [640, 400, 30, .399, 'mesh']
        outside = [None, None, 0, 0, 'fov']
        missing = [None, None, 0, 0, 'no_source']
        self.truth = dict(scene=dict(xyz=[[5,3,2], [5,3,1], None], fps=50),
                          channels=[[visible, large, missing],
                                    [large, hidden, missing],
                                    [outside, outside, missing],
                                    [outside, outside, missing]])
        self.dump('rendered/truth.json', self.truth)
        no = [-1, -1, 0]
        ok = [.5, .5, .95]
        frames = [[ok, ok, no, no], [[.5, .6, .7], ok, no, no], [no, no, ok, no]]
        self.record = dict(id='pixels', fps=50, mount=1, confirmed=False,
                           scoreEligible=False, synthetic=True, frames=frames)
        self.dump('cnn.jsonl', self.record)
        frames[0][3] = [.5, .5, .5]
        self.dump('tracks.jsonl', self.record)
        self.seal = {name:hashlib.sha256((self.root/name).read_bytes()).hexdigest()
                     for name in ('tracks.jsonl', 'pixels/video.json')}
        self.dump('sealed.json', self.seal)

    def dump(self, name, data):
        (self.root/name).write_text(json.dumps(data))

    def test_visible_radius_misses_and_no_source(self):
        result = audit(self.root)
        self.assertFalse(result['cnnSealed'])
        self.assertTrue(result['tracksSealed'])
        self.assertFalse(result['scoreEligible'])
        a = result['before']['aggregate']
        self.assertEqual((a['frames'], a['visible'], a['predicted'], a['correct']), (12,3,5,2))
        self.assertEqual(a['precision'], 2/5)
        self.assertEqual(a['recall'], 2/3)
        self.assertEqual(a['missed'], 1)
        self.assertEqual(a['missedNoPrediction'], 0)
        self.assertEqual(a['falseNoSource'], 1)
        self.assertEqual(a['falseByReason'], dict(no_source=1, mesh=1, off_target=1))
        self.assertEqual(result['before']['ticks']['pairedCorrect'], 1)
        self.assertEqual(result['before']['ticks']['noSource'], 1)
        self.assertEqual(result['after']['aggregate']['falseByReason']['fov'], 1)
        for which in ('before','after'):
            for key in ('frames','correct','visible','missed','falsePositive'):
                self.assertEqual(result[which]['aggregate'][key],
                                 sum(row[key] for row in result[which]['cameras'].values()))

    def test_seal_checked_before_truth(self):
        (self.root/'rendered/truth.json').unlink()
        self.dump('sealed.json', {**self.seal, 'tracks.jsonl':'bad'})
        with self.assertRaisesRegex(ValueError, 'tracks.jsonl'):
            audit(self.root)
        (self.root/'sealed.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'sealed.json'):
            audit(self.root)

    def test_cnn_digest_and_consistency(self):
        self.dump('sealed.json', {**self.seal, 'cnn.jsonl':'bad'})
        with self.assertRaisesRegex(ValueError, 'cnn.jsonl'):
            audit(self.root)
        self.dump('sealed.json', self.seal)
        self.record['frames'][0][1] = [-1,-1,0]
        self.dump('cnn.jsonl', self.record)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            audit(self.root)

    def filtered_run(self):
        folder = self.root/'filtered'
        (folder/'pixels').mkdir(parents=True)
        for key in ('clock.json', 'C1.mp4', 'C2.mp4', 'C3.mp4', 'C4.mp4'):
            self.dump('pixels/'+key, [key])
        for path in (self.root/'pixels').iterdir():
            target = folder/'pixels'/path.name
            target.hardlink_to(path)
            self.seal['pixels/'+path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.dump('sealed.json', self.seal)
        self.record['frames'][2][2] = [-1., -1., 0.]
        self.seal_second(self.record)
        return folder

    def seal_second(self, record):
        self.dump('filtered/tracks.jsonl', record)
        digest = hashlib.sha256((self.root/'filtered/tracks.jsonl').read_bytes()).hexdigest()
        self.dump('filtered/sealed.json', {**self.seal, 'tracks.jsonl':digest})

    def test_filter_only_suppresses(self):
        folder = self.filtered_run()
        result = audit(self.root, folder)
        self.assertEqual(result['after']['aggregate']['falseNoSource'], 1)
        self.assertEqual(result['filtered']['aggregate']['falseNoSource'], 0)
        self.assertEqual(result['filtered']['aggregate']['correct'], 2)
        self.assertEqual(result['filtered']['aggregate']['predicted'], 5)
        for index, point in ((0, [.49, .5, .95]), (0, [.5, .5, .8]), (2, [.2, .4, .9])):
            record = json.loads(json.dumps(self.record))
            record['frames'][0][index] = point
            self.seal_second(record)
            with self.assertRaisesRegex(ValueError, 'only remove'):
                audit(self.root, folder)

    def test_second_run_seal_and_video_integrity(self):
        folder = self.filtered_run()
        (folder/'tracks.jsonl').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'filtered/tracks.jsonl'):
            audit(self.root, folder)
        self.seal_second(self.record)
        (folder/'pixels/C3.mp4').unlink()
        (folder/'pixels/C3.mp4').write_bytes(b'different camera data')
        with self.assertRaisesRegex(ValueError, 'video bytes'):
            audit(self.root, folder)
        self.seal['pixels/C3.mp4'] = 'unrelated'
        self.seal_second(self.record)
        with self.assertRaisesRegex(ValueError, 'video seal'):
            audit(self.root, folder)

    def test_partial_render_and_missing_xyz(self):
        self.truth['channels'][0].pop()
        self.dump('rendered/truth.json', self.truth)
        with self.assertRaisesRegex(ValueError, 'clock'):
            audit(self.root)
        self.truth['channels'][0].append([300, 200, 8, .8, 'visible'])
        self.dump('rendered/truth.json', self.truth)
        with self.assertRaisesRegex(ValueError, 'no_source'):
            audit(self.root)


if __name__ == '__main__':
    unittest.main()
