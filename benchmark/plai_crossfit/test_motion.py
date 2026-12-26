"""Fixed synthetic fixtures exercise invariants only. They are never benchmark evidence."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import motion


class MotionTests(unittest.TestCase):
    def test_no_future_inputs_and_cuts(self):
        m = np.zeros((6*80, 2))
        x, y, _ = motion.examples(m)
        m[12:18] = [18, 9]
        x2, y2, _ = motion.examples(m)
        self.assertEqual((y[0], y2[0]), (0, 1))
        np.testing.assert_array_equal(motion.features(x[:1]), motion.features(x2[:1]))
        m[14] = np.nan
        x3, y3, rejected = motion.examples(m)
        self.assertEqual(rejected, 3)
        self.assertTrue(np.isfinite(x3).all())
        self.assertEqual(y3.sum(), 0)
        with self.assertRaisesRegex(ValueError, 'variation'):
            motion.fit(x3, y3)

    def test_split_checks(self):
        with self.assertRaisesRegex(ValueError, 'authorization'):
            motion.run(None, None, authorized=False)
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder)/'fake.mp4'
            video.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                motion.extract(video, 1, None, exclude=motion.sha(video))
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                motion.extract(video, 1, 'wrong')
            with patch.object(motion, 'probe', return_value=(90, 540)):
                with self.assertRaisesRegex(ValueError, 'duration'):
                    motion.extract(video, 95, None)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
    def test_compressed_private_roundtrip_and_frozen_model(self):
        with tempfile.TemporaryDirectory() as folder:
            def clip(seconds, period):
                path = Path(folder)/f'fixture-{seconds}-{period}.mp4'
                video = (f'color=black:size=320x180:rate=6:duration={seconds},'
                         f"drawbox=x=135:y=20:w=20:h=68:color=white:t=fill:enable='lt(mod(t,{period}),1)'")
                subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', video,
                                '-c:v', 'mpeg4', '-q:v', '2', str(path)], check=True)
                return path

            train, a, b = clip(130, 4), clip(70, 3), clip(70, 5)
            weights = Path(folder)/'private.npz'
            with patch.object(motion, 'TRAIN_SECONDS', 130), patch.object(motion, 'TEST_SECONDS', 70):
                first = motion.run(train, a, authorized=True, weights=weights,
                                   train_sha256=motion.sha(train), test_sha256=motion.sha(a))
                second = motion.run(train, b, authorized=True)
                with self.assertRaisesRegex(ValueError, 'new private'):
                    motion.run(train, a, authorized=True, weights=weights)
            raw = weights.read_bytes()
            self.assertEqual(weights.stat().st_mode & 0o777, 0o600)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), first['modelSha256'])
            self.assertEqual(first['modelSha256'], second['modelSha256'])
            self.assertNotEqual(first['validation'], second['validation'])
            self.assertFalse(first['scoreEligible'])
            self.assertTrue(first['bothSourceHashesChecked'])
            self.assertEqual(motion.forecast(raw, np.zeros((1,12,2))).shape, (1,))


if __name__ == '__main__':
    unittest.main()
