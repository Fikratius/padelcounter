"""Focused non-media tests for end-of-flight recovery and forecast isolation."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import plai_source_arc as arc
from . import plai_arc_trial as trial
from . import plai_reacquire as recover
from . import plai_terminal_vote as vote
from .test_plai_twin_gap import frame
from . import plai_terminal_review as review


def frames(n, drop=None):
    for i in range(n):
        yield str(i) if i == drop else f'{i} 40 {455+i*5} 105 3 3 91 150'


def rig(n=25, missing=True, wrong=False):
    yield dict(schema='swoosh-rays-v1',fps=50,clockId='twin-pixels',start=0,mountSide=1)
    for i in range(n):
        f = frame(i, (0,) if missing and i==10 else (0,1))
        if wrong and i == 10:
            f['candidates'][-1]['direction'] = [0.,1.,0.]
        yield f


class Replay(unittest.TestCase):
    def test_review_keeps_misses_and_rejects_duplicate_centres(self):
        truth = [dict(frame=1,x=2.,y=3.),dict(frame=2,x=3.,y=4.),
                 dict(frame=3,x=1.,y=1.),dict(frame=4,x=None,y=None)]
        samples = [dict(frame=1,x=5.,y=7.),dict(frame=3,x=20.,y=20.)]
        result = review.locations(samples,truth)
        self.assertEqual(result,dict(sampled=4,visible=3,within5px=1,outside5px=1,missing=1))
        with self.assertRaises(ValueError):
            review.locations(samples+samples,truth)

    def test_review_requires_sealed_proposals(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/'events.jsonl'
            file.write_text('{"scoreEligible": false}\n')
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            self.assertEqual(len(review.checked(file,digest)),1)
            file.write_text('{"scoreEligible": true}\n')
            with self.assertRaises(ValueError):
                review.checked(file,digest)
            with self.assertRaises(ValueError):
                review.checked(file,hashlib.sha256(file.read_bytes()).hexdigest())

    def test_actual_rays_only(self):
        raw = list(rig(missing=False))
        out = list(recover.released(rig(),iter(raw)))
        self.assertEqual(out[11]['candidates'],raw[11]['candidates'])
        self.assertEqual(out[11]['readyAt'],raw[19]['readyAt'])
        self.assertEqual(len(out),len(raw)-8)
        self.assertEqual(out[:12],list(recover.released(rig(19),rig(19,False))))
        for input_stream in [rig(),rig(25,False,True)]:
            result = list(recover.released(rig(),input_stream))
            self.assertEqual(len(result[11]['candidates']),1)

    def test_equal_control_lag_and_packet_checks(self):
        out = list(recover.released(rig(),rig(25,False),control=True))
        self.assertEqual(len(out[11]['candidates']),1)
        self.assertAlmostEqual(out[11]['readyAt']-out[11]['t'],.36)
        with self.assertRaises(ValueError):
            list(recover.released(rig(),rig(24)))
        with self.assertRaises(ValueError):
            list(recover.released(rig(25,False),rig()))

    def test_pixel_prefix_and_no_synthetic_measurement(self):
        full = list(arc.track(arc.read(frames(37,5))))
        self.assertTrue(len(full)>8)
        self.assertTrue(all(not r['scoreEligible'] and r['frame']!=5 for r in full))
        early = list(arc.track(arc.read(frames(24,5))))
        self.assertEqual(early,[r for r in full if r['readyFrame']<24])
        self.assertFalse(list(arc.track(arc.read(frames(10)))))

    def test_masks_and_clock(self):
        for line in ('0 120 200 60 4 4 110 140','0 120 755 55 3 3 115 125','1',
                     '0 5 nan 100 2 2 118 128'):
            with self.assertRaises(ValueError):
                list(arc.read([line]))

    def test_weak_seed_and_motion(self):
        weak = [f'{i} -30 {400+i*3} 100 3 2 122 150' for i in range(30)]
        self.assertEqual(list(arc.track(arc.read(weak,strict=True))),[])
        self.assertTrue(list(arc.track(arc.read(weak))))
        still = [f'{i} 30 400 200 3 2 95 140' for i in range(30)]
        self.assertFalse(list(arc.track(arc.read(still))))

    def test_no_end_from_truncation(self):
        pixels = list(arc.track(arc.read(frames(40))))
        self.assertEqual(list(trial.bursts(pixels,1.5)),[])
        self.assertEqual(len(list(trial.bursts(pixels,6.))),1)

    def test_terminal_uses_no_late_measurements(self):
        a = np.array([[i/30,400+i*4,80] for i in range(90)])
        self.assertEqual(vote.terminal(1.,a),vote.terminal(1.,a[:60]))
        self.assertGreater(vote.terminal(1.,a)[0],0)
        self.assertEqual(vote.terminal(1.,a[:2]),(0.,0))

    def test_no_duplicate_across_channels(self):
        item = dict(t=.4, availableAt=4., nearProbability=.5, scoreEligible=False)
        payload = list(arc.track(arc.read(frames(35))))
        out = list(vote.combine([item],[dict(item,sourceLastFlight=.4)],payload))
        self.assertEqual(len(out),1)
        self.assertFalse(out[0]['scoreEligible'])
        with self.assertRaises(ValueError):
            list(vote.combine([dict(item,availableAt=.6)],[],payload))

    @unittest.skipUnless(all(shutil.which(p) for p in ['g++','ffmpeg','ffprobe']),
                         'Requires native red-court toolchain')
    def test_cpp_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'spots'
            movie = Path(tmp)/'dummy.mp4'
            spots = Path(tmp)/'spots.txt'
            subprocess.run(['g++','-O2','-std=c++17',str(Path(arc.__file__).with_name('plai_spots.cpp')),
                            '-o',str(exe)], check=True)
            # Only the central patch should survive. All three flash on at tick 3.
            boxes = ','.join("drawbox=%d:90:6:6:yellow:fill:enable='gte(n,3)'"%x
                             for x in [200,940,1500])
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=black:size=1920x1080:r=30',
                            '-vf',boxes,'-frames:v','9','-an','-c:v','libx264',
                            '-threads','1','-pix_fmt','yuv420p',str(movie)],check=True)
            arc.extract(movie,exe,spots)
            hits = [r for line in arc.read(spots.read_text().splitlines()) for r in line]
            self.assertTrue(hits)
            self.assertTrue(all(abs(h[1]-472.5)<4 for h in hits))


if __name__ == '__main__':
    unittest.main()
