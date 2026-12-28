"""Synthetic, local tests for masked detection, replay time, and bounce scoring."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import plai_flash as flash, plai_close as close
from .plai_flash_review import impacts


def rows(n):
    for i in range(n):
        yield [(400+i*4.,111.,.8)] if i != 8 else []



def responses(n):
    return [dict(estimateAt=i/5,availableAt=i/5+2.94,nearProbability=.5,scoreEligible=False)
            for i in range(n)]


class FlashTests(unittest.TestCase):
    def test_no_interpolation_or_backdating(self):
        observed = list(flash.track(rows(43)))
        self.assertTrue(len(observed)>20)
        self.assertNotIn(8,[p['frame'] for p in observed])
        self.assertTrue(all(p['readyFrame']==p['frame']+12 and not p['scoreEligible']
                            for p in observed))
        for stop in [9,13,17,22,25,36]:
            self.assertEqual([p for p in observed if p['readyFrame']<stop],list(flash.track(rows(stop))))

    def test_stationary_or_weak(self):
        for dx,p in [(0.,.9),(.3,.9),(7.,.12)]:
            self.assertEqual(list(flash.track([[(411.+i*dx,122.,p)] for i in range(30)])),[])

    def test_input_shape_and_masks(self):
        for s in ['0 3','9','0 32 451 nan 2 3 1 160 113 123 70 88 0 1 2']:
            with self.assertRaises(ValueError):
                flash.features(flash.parse(s,0))
        for x,y in [(336.71,152.78),(800,25)]:
            self.assertEqual(len(flash.parse(f'0 32 {x} {y} 2 3 1 160 113 123 70 88 0 1 2',0)),0)

    def test_training_and_prediction_are_separate(self):
        positive = '75 441 89 2 4 6 141 124 150 60 70 4 1 65'
        negative = '32 528 199 6 6 31 110 111 121 30 81 38 2 83'
        src = [f'{i} {positive} {negative}' for i in range(10)]
        labels = [dict(frame=i,x=441.,y=89.) for i in range(10)]
        m = flash.train(src,labels)
        self.assertEqual(m['positives'],10)
        self.assertEqual(list(flash.scored(m,src,1)),list(flash.scored(m,src,7)))
        self.assertEqual(list(flash.scored(m,src))[0][0][0],441.)
        with self.assertRaises(ValueError):
            flash.train(src,[dict(r,side='far') for r in labels])

    @unittest.skipUnless(shutil.which('g++'),'compiler unavailable')
    def test_extractor_clock_motion_and_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d)/'spots')
            subprocess.run(['g++','-std=c++17','-O2',str(Path(flash.__file__).with_suffix('.cpp')),
                            '-o',exe],check=True)
            a = np.full((8,3,540,960),128,'u1')
            a[:,0] = 60
            a[3,0,100:103,410:413] = 160
            a[3,0,30:33,60:63] = 230
            a[3,0,30:33,760:763] = 230
            a[:,0,90:93,450:453] = 190
            out = subprocess.check_output([exe],input=a.tobytes()).decode().splitlines()
            self.assertEqual(len(out),8)
            r, = flash.parse(out[3],3)
            self.assertEqual(list(r[1:3]),[411.,101.])
            self.assertEqual(subprocess.run([exe],input=b'x').returncode,2)


class CloseTests(unittest.TestCase):
    @staticmethod
    def pixels():
        return [dict(frame=i,x=400+(i-100)*5,y=110,readyFrame=i+12,scoreEligible=False,
                     provenance='source_candidate') for i in range(100,136)]

    def test_closed_window(self):
        a=self.pixels()
        self.assertEqual(list(close.calls(a,[],responses(30),180)),[])
        event, = close.calls(a,[],responses(30),300)
        self.assertEqual(event['side'],'near')
        self.assertFalse(event['scoreEligible'])
        self.assertAlmostEqual(event['availableAt']-event['t'],close.LAG)
        more = a+[dict(p,frame=p['frame']+300,readyFrame=p['readyFrame']+300) for p in a]
        self.assertEqual(event,list(close.calls(more,[],responses(100),630))[0])

    def test_late_bounce_and_mask_rejection(self):
        a=self.pixels()
        impact=dict(t=4.45,availableAt=9.4,provenance='source_floor_candidate',
                    bounceSide='near',scoreEligible=False)
        self.assertEqual(list(close.calls(a,[],responses(30),300)),
                         list(close.calls(a,[impact],responses(30),300)))
        with self.assertRaises(ValueError):
            close.observations([dict(a[0],x=70)])
        with self.assertRaises(ValueError):
            list(close.calls(a,[],responses(25)[::2],300))

    def test_bounce_checks_require_both_time_and_distance(self):
        p=dict(provenance='source_floor_candidate',frame=42,scoreEligible=False,x=380.,y=94.,bounceSide='far')
        b=dict(frame=40,x=380.,y=94.,role='second',side='far',confidence='high')
        for candidate,expected in [(p,1),(dict(p,frame=43),0),(dict(p,y=103.),0)]:
            counts=impacts([candidate],[],[b])['second']
            self.assertEqual(counts['correctHalf'],expected)
            self.assertEqual(counts['tracked'],0)
        with self.assertRaises(ValueError):
            impacts([p],[],[b,b])
