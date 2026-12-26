"""Synthetic controls only. No tests here measure real PLAI accuracy."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from benchmark.plai_blind.replay import replay, save
from .__main__ import run, scan
from .track import H, HZ, W, evidence


class TestTracks(unittest.TestCase):
    def test_ambiguous_stale_slow_and_scattered(self):
        a = [(240+7*i, 208, True) for i in range(8)]
        b = [(240+7*i, 45, True) for i in range(8)]
        self.assertEqual(evidence([[c] for c in a])['sideCue'], 'near')
        self.assertEqual(evidence([[c] for c in b])['sideCue'], None)
        self.assertEqual(evidence([list(p) for p in zip(a,b)])['reason'], 'ambiguous')
        self.assertFalse(evidence([[c] for c in a] + [[]]*6)['terminalTrack'])
        self.assertFalse(evidence([[(240+i, 208, True)] for i in range(10)])['terminalTrack'])
        self.assertFalse(evidence([[c] for c in a[:4]]+[None]+[[c] for c in a[4:]])['terminalTrack'])
        self.assertFalse(evidence([[(240+7*i, 210+(-1)**i*8, True)] for i in range(8)])['terminalTrack'])


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class TestReplay(unittest.TestCase):
    def fixture(self, path, overlay):
        cmd = ['ffmpeg', '-v','error', '-f','rawvideo', '-pix_fmt','yuv420p',
               '-s',f'{W}x{H}', '-framerate',str(HZ), '-i','pipe:0',
               '-c:v','mpeg4', '-q:v','2', str(path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(HZ*11):
                y = np.full((H,W), 48, dtype=np.uint8)
                u, v = np.full((2,H//2,W//2), 128, dtype=np.uint8)
                x = 260 + (i%HZ-9)*8
                if i%HZ >= 9:
                    if overlay:
                        # Moving compact white spot inside the masked court edge.
                        j = x-118
                        y[82:86, j:j+4] = 230
                    if i//HZ in (2, 5):
                        z = 204 if i//HZ == 2 else 44
                        y[z:z+4,x:x+4] = 210
                        u[z//2:z//2+2,x//2:x//2+2] = 60
                    if i//HZ == 8:  # large moving shirt
                        y[200:233,x:x+35] = 210
                y[140:144, 278:282] = 215  # static glare
                proc.stdin.write(y.tobytes()+u.tobytes()+v.tobytes())
            proc.stdin.close()
            self.assertEqual(proc.wait(), 0)
        return path

    def test_sparse_decode_mask_hash_and_original_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = self.fixture(root/'test.mp4', True)
            other = self.fixture(root/'other.mp4', False)
            pred, out = root/'p.json', root/'enriched.json'
            doc = replay(video, dict(format='golden', setsToWin=2))
            doc['synthetic'] = True
            doc['points'] = [dict(start=t-2,t=t,side=None,team=None,reason='weak_vote') for t in (3,6,9)]
            digest = save(doc, pred)
            with self.assertRaisesRegex(ValueError,'forecast hash'):
                run(video, pred, '0'*64)
            with self.assertRaisesRegex(ValueError,'source hash'):
                run(other, pred, digest)
            counts = run(video, pred, digest, out)
            self.assertEqual(counts['terminalTracks'], 2)
            self.assertEqual(counts['sideCues'], 1)
            enriched = json.loads(out.read_bytes())
            self.assertEqual(enriched.pop('terminalEvidence')['predictionSha256'], digest)
            observed = [p.pop('ballMotion') for p in enriched['points']]
            self.assertEqual([r['sideCue'] for r in observed], ['near', None, None])
            self.assertEqual(observed, scan(other, [3*HZ,6*HZ,9*HZ]))
            self.assertEqual(enriched, doc)
            with self.assertRaisesRegex(ValueError,'new private'):
                run(video, pred, digest, out)


if __name__ == '__main__':
    unittest.main()
