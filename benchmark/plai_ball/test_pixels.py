"""Clock and streaming invariants with a padded frame buffer and a spy detector."""
from contextlib import nullcontext
from fractions import Fraction
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from . import pixels


class Pixels(unittest.TestCase):
    def test_fractional_clocks(self):
        hz, samples = pixels._clock(2781.503033,83446)
        self.assertEqual(hz,30)
        np.testing.assert_array_equal(samples,np.arange(0,83446,5))
        hz, samples = pixels._clock(1001,30000)
        self.assertEqual(hz,30000/1001)
        self.assertEqual(len(samples),6006)
        with self.assertRaises(ValueError):
            pixels._clock(100,2743)

    def test_stream_only_mask_before_resize_reset_and_partial_batch(self):
        class Plane(bytearray):
            pass
        def plane(w,h,value):
            a = Plane(bytes([value])*((w+16)*h))
            a.width, a.height, a.line_size = w,h,w+16
            return a
        buffers = [[plane(1920,1080,v),plane(960,540,90),plane(960,540,95)] for v in (40,200)]
        stream = NS(codec_context=NS())
        def decode(selected):
            self.assertIs(selected, stream)
            for i in range(31):
                yield NS(width=1920,height=1080,format=NS(name='yuv420p'),pts=i,time_base=Fraction(1,30),
                         planes=buffers[int(i>=14)],is_corrupt=False)
        video = NS(streams=NS(video=[stream]),decode=decode)
        def resize(a,size,**kw):
            if size == (960,540):
                self.assertTrue(np.all(a[:303,:672]==16))
                self.assertNotEqual(a[303,671],16)
                self.assertTrue(np.all(a[:162,1248:]==16))
                self.assertNotEqual(a[162,1248],16)
            return a[::a.shape[0]//size[1],::a.shape[1]//size[0]]
        def candidates(now,older):
            self.assertTrue(np.all(now[1][:152,:336]==128))
            self.assertTrue(np.all(now[2][:152,:336]==128))
            self.assertTrue(np.all(now[1][:81,624:]==128))
            self.assertTrue(np.all(now[2][:81,624:]==128))
            self.assertEqual(now[0][250,450],older[0][250,450])
            return np.full(12,450),np.full(12,250)
        batches = []
        def detect(model, patches, positions):
            batches.append(len(patches))
            self.assertEqual(patches.shape[1:],(12,16,16,5))
            return np.concatenate([patches[:,:,0,0,:1],positions],axis=2)
        cv = NS(resize=resize,INTER_AREA=1,setNumThreads=lambda n:None,absdiff=lambda a,b:np.abs(a.astype(int)-b))
        detector = NS(restore=lambda path:None,detect=detect,torch=NS(set_num_threads=lambda n:None))
        wpt = NS(K=12,R=8,PATCH=(12,16,16,5),SMALL=(90,160,3),candidates=candidates)
        modules = {'av':NS(open=lambda *a,**kw:nullcontext(video)), 'cv2':cv,
                   'benchmark.wpt_rallies':NS(detector=detector,extract=wpt)}
        with patch.dict(sys.modules,modules), patch.object(pixels,'BATCH',16):
            scores, mini, cuts, hz = pixels.extract('mock',31/30,31)
            with self.assertRaisesRegex(ValueError,'incomplete'):
                pixels.extract('mock',32/30,32)
        self.assertEqual(batches[:2],[16,15])
        self.assertEqual((hz,cuts,mini.shape,scores.shape),(30,[14],(7,90,160,3),(31,12,3)))
        np.testing.assert_array_equal(scores[14,0],[200,901,501])
        self.assertEqual(buffers[0][0][0],40)
