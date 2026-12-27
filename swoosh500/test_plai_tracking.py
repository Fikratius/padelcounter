"""Regression cases for the neural, prefix-only alternative and sparse intake."""
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

from . import plai_screening as screening
from .plai_flight import Fly, Tracker
from .plai_optics import Camera
from .test_plai_optics import frame


class Neural(unittest.TestCase):
    def test_bounded_flight_and_duplicate_cells(self):
        fly = Fly()
        def hit(x):
            return fly.step(np.array([[2., x, 500.], [1., x, 500.]]))
        self.assertFalse(hit(800).any())
        self.assertFalse(hit(812).any())
        np.testing.assert_array_equal(hit(824), [6,412,250,6,0])
        for i in range(100):
            hit(824)
        self.assertEqual(sum(fly.visits.values()),30)
        self.assertFalse(hit(824).any())
        for _ in range(31):
            fly.step(np.empty((0,3)))
        self.assertFalse(fly.visits)

    def test_wpt_mask_and_tick_reset(self):
        camera = Camera(Tracker())
        for i in range(4):
            self.assertIsNone(camera.observe(i/30,frame()))
        for i in range(4):
            self.assertIsNone(camera.observe(10+i/30,frame()))
        row = camera.observe(10+4/30,frame())
        self.assertEqual(row[1],1)
        self.assertFalse(row[2:].any())
        self.assertEqual(len(camera.tracker.model.patches),0)
        self.assertEqual(len(camera.tracker.fly.frames),5)


class Intake(unittest.TestCase):
    def test_constant_and_blank_score_have_no_candidate(self):
        crop = np.zeros((96,184),np.uint8)
        self.assertIsNone(screening.numeric_state(crop))
        for y in (24,64):
            crop[y-8:y+8,37:45] = 210
        frame = MagicMock()
        raw = np.zeros((1080,1920),np.uint8)
        raw[40:136,360:544] = crop
        frame.reformat.return_value.to_ndarray.return_value = raw
        with patch.object(screening,'RemoteVideo'), patch('av.open') as op:
            video = op.return_value.__enter__.return_value
            stream = video.streams.video[0]
            stream.time_base = 1/90000
            video.decode.side_effect = lambda s: iter([frame])
            self.assertEqual(screening.sample('https://example.invalid/film',1800),(12,1))
            video.decode.assert_called_with(stream)
            self.assertEqual(stream.codec_context.skip_frame, 'NONKEY')
        with self.assertRaises(ValueError):
            screening.numeric_state(crop[:10])

    def test_bounded_range_read_and_seek(self):
        import io
        class Reply(io.BytesIO):
            status = 206
        raw = bytes(range(128))*12000

        def fetch(request, timeout):
            a,b = map(int,request.headers['Range'].split('=')[1].split('-'))
            response = Reply(raw[a:b+1])
            response.headers = {'Content-Range':f'bytes {a}-{b}/{len(raw)}'}
            return response

        with patch('urllib.request.urlopen',side_effect=fetch):
            with screening.RemoteVideo('https://example.invalid/film') as source:
                self.assertEqual(source.read(26),raw[:26])
                source.seek(-12,2)
                self.assertEqual(source.read(70),raw[-12:])
                source.seek(23)
                self.assertEqual(source.read(4),raw[23:27])
                self.assertEqual(source.requests,3)
                with self.assertRaises(OSError):
                    source.seek(-2)
