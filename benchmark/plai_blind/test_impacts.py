"""Synthetic acoustic unit tests. No actual match labels."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from .impacts import analyze, groups, impulses, sha


class Impacts(unittest.TestCase):
    def test_noise_echo_and_quiet(self):
        x = np.full(2000,60.)
        self.assertFalse(impulses(x))
        x[200::200] = 700
        x[203::200] = 400
        seq = impulses(x)
        self.assertEqual(seq,list(range(1,10)))
        self.assertEqual(groups(seq,12),[dict(start=1.,t=9.,team=None,impulses=9)])
        self.assertFalse(groups(seq,10.))
        self.assertFalse(groups([1,1.1,2,3],10.))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires FFmpeg')
    def test_no_audio_and_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for audio in (False,True):
                path = root/('silent'+str(audio)+'.mp4')
                cmd = ['ffmpeg','-v','error','-f','lavfi','-i','color=size=320x180:rate=30:duration=4']
                if audio:
                    cmd += ['-f','lavfi','-i','anullsrc=r=16000:cl=mono:d=4']
                subprocess.run(cmd+['-c:v','mpeg4',str(path)],check=True)
                output = root/'out.json'
                r = analyze(path,sha(path),output)
                if audio:
                    self.assertEqual(r['windows'],0)
                    self.assertFalse(json.loads(output.read_bytes())['visualInput'])
                else:
                    self.assertEqual(r['status'],'no_audio')
                    self.assertFalse(output.exists())
