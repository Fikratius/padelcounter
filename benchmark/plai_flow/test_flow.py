"""Synthetic controls for direction persistence, camera cuts and privacy."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from .activity import grid, segment, CELLS, H, W, HZ
from .__main__ import replay, sha


class Segmentation(unittest.TestCase):
    def test_masked_geometry(self):
        idx, groups, areas = grid()
        y, x = np.unravel_index(idx, (H, W))
        self.assertFalse(((y<=.28*H+1) & (x<=.35*W+1)).any())
        self.assertEqual(areas.sum(),len(groups))

    def test_persistence_cuts_and_unfinished_tail(self):
        data = np.zeros((240, 2, 2, CELLS))
        data[24:54, 0] = 1
        data[24:54, 1] = 4  # same slow steady translation
        data[90:123] = 1
        data[168:191] = 1
        data[210:] = 1
        windows, tail = segment(data, [180])
        self.assertEqual(windows, [(90,122,0)])
        self.assertTrue(tail)

    def test_quiet_and_unilateral(self):
        data = np.zeros((120,2,2,CELLS))
        data[24:60,:,0] = 1
        self.assertEqual(segment(data, []), ([], False))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class Video(unittest.TestCase):
    def fixture(self, root, opaque):
        path = root/f'fixture-{opaque}.mov'
        # Lossless rawvideo keeps the test independent of neighboring codec blocks.
        cmd = ['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24',
               '-s','320x180','-framerate','6','-i','pipe:0','-c:v','rawvideo',str(path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(HZ*30):
                frame = np.full((H,W,3), 35, dtype=np.uint8)
                if opaque:
                    frame[:48,:110] = (i*41)%256
                if 54<=i<84 or 114<=i<150:
                    x = 130 + 8*(i%5)
                    frame[15:27,x:x+10] = 212
                    frame[77:106,x:x+21] = 220
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            self.assertEqual(proc.wait(),0)
        return path

    def test_overlay_does_not_change_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b = (self.fixture(Path(folder), value) for value in (False,True))
            rules = dict(format='golden',setsToWin=2)
            left, right = replay(a,rules,sha(a)), replay(b,rules,sha(b))
            self.assertNotEqual(left.pop('videoSha256'), right.pop('videoSha256'))
            self.assertEqual(left, right)
            self.assertFalse(left['audioUsed'] or left['scoreEligible'])
            self.assertEqual(len(left['points']), 2)
            for p,t in zip(left['points'], (14,25)):
                self.assertAlmostEqual(p['t'], t, delta=.5)


if __name__ == '__main__':
    unittest.main()
