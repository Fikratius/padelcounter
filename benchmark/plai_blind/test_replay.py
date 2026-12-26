"""Synthetic clock/overlay/score invariants only. These tests do not measure winners."""
from collections import deque
import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from .replay import bilateral, project, replay, save, sha
from .verify import score_progress

RULES = dict(format='golden',setsToWin=2)


class Movement(unittest.TestCase):
    def test_half_second_lag_is_bounded(self):
        recent = deque(maxlen=4)
        gate = np.array([18,9])
        moves = np.array([[18,0],[0,0],[0,0],[0,9],[0,0],[0,0],[0,0],[20,0],[20,9]])
        self.assertEqual([i for i,m in enumerate(moves) if bilateral(m,gate,recent,True)], [3,8])
        self.assertEqual([i for i,m in enumerate(moves) if bilateral(m,gate,recent,False)], [8])

    def test_change_ends_unknowns_and_cuts(self):
        rows = [dict(t=t, side='near') for t in range(1,10)]
        self.assertEqual([r['team'] for r in project(rows,RULES,[])], [0]*4+[1]*5)
        self.assertEqual([r['team'] for r in project(rows,RULES,[4.5])], [0]*4+[None]*5)
        rows[2]['side'] = None
        result = project(rows,RULES,[])
        self.assertEqual([r['team'] for r in result], [0,0]+[None]*7)
        self.assertEqual(score_progress(result,RULES)['pointCount'], 2)

    def test_tie_break_switch(self):
        # Alternate winners from the initial camera end until 6-6.
        sides = (['near']*8 + ['far']*8)*3
        sides += ['near']*6+['far']+['near']
        rows = [dict(t=i,side=side) for i,side in enumerate(sides)]
        result = project(rows,RULES,[])
        self.assertEqual(score_progress(result,RULES)['setScores'], [[7,6]])
        self.assertEqual([r['team'] for r in result[-8:]], [0]*8)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg and ffprobe')
class Video(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def fixture(self, suffix, moving=True):
        path = self.root / (str(suffix)+'.mov')
        # Uncompressed frames avoid codec spill between score graphics and neighbouring pixels.
        cmd = ['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','320x180',
               '-framerate','6','-i','pipe:0','-c:v','rawvideo','-pix_fmt','rgb24',str(path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(90):
                frame = np.full((180,320,3), 45,dtype=np.uint8)
                frame[:40,:92,:] = (i*13+suffix)%255
                if moving and 48<=i<72:
                    x = 130+(i%3)*18
                    frame[22:34,x:x+12] = 230
                    frame[66:90,x:x+16] = 230
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            self.assertEqual(proc.wait(), 0)
        return path

    def test_changing_board_has_no_effect(self):
        first, second = self.fixture(0), self.fixture(137)
        for mode in ({},{'lagged':True},{'adaptive':True}):
            with self.subTest(**mode):
                self.assert_invariant(first,second,mode)

    def assert_invariant(self,first,second,mode):
        a = replay(first,RULES,**mode)
        b = replay(second,RULES,**mode)
        self.assertNotEqual(a.pop('videoSha256'), b.pop('videoSha256'))
        self.assertEqual(a,b)
        self.assertEqual(a['samples'],90)
        self.assertEqual(len(a['points']),1)
        self.assertFalse(a['scoreEligible'])
        self.assertFalse(a['referenceProvided'])

    def test_only_scoreboard_moves_no_events(self):
        path = self.fixture(4,False)
        doc = replay(path,RULES,sha(path))
        self.assertEqual(doc['points'],[])
        out = self.root/'pred.json'
        self.assertEqual(save(doc,out),sha(out))
        with self.assertRaises(FileExistsError):
            save(doc,out)
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            replay(path,RULES,'0'*64)


if __name__ == '__main__':
    unittest.main()
