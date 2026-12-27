"""Streaming optics tests with native, synthetic YUV frames and no media files."""
from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

from .plai_optics import Camera, blobs, flight, observations, planes


def pixels(plane):
    return np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:plane.height, :plane.width]


def frame(light=80, ball=None):
    image = av.VideoFrame(1920, 1080, 'yuv420p')
    for i, plane in enumerate(image.planes):
        a = pixels(plane)
        a.fill(light if i == 0 else 128)
        if ball is not None:
            scale = 2 if i == 0 else 1
            x, y = ball
            a[(y-2)*scale:(y+2)*scale, (x-2)*scale:(x+2)*scale] = (200, 65, 105)[i]
    return image


class OpticsTests(unittest.TestCase):
    def test_mask_each_native_plane_before_downsampling_without_mutating_input(self):
        image = frame()
        for plane, value in zip(image.planes, (80, 77, 96)):
            pixels(plane).fill(value)
        for i, (a, original, hidden) in enumerate(zip(planes(image), (80, 77, 96), (16, 128, 128))):
            self.assertEqual(a.shape, (540, 960))
            expected = np.full_like(a, original)
            expected[:152, :336] = hidden
            # The 303 masked luma rows leave half of output row 151 visible.
            if i == 0:
                expected[151, :336] = (original + hidden) // 2
            expected[:81, 624:] = hidden
            np.testing.assert_array_equal(a, expected)
            self.assertTrue((pixels(image.planes[i]) == original).all())

    def test_hidden_motion_cannot_change_observations(self):
        camera = Camera()
        for i in range(10):
            image = frame(ball=(70 + i*8, 90))
            for k, p in enumerate(image.planes):
                size = 2 if k == 0 else 1
                pixels(p)[:81*size, 624*size:] = (i*25, 70, 95)[k]
            row = camera.observe(i/30, image)
            if i in (4, 9):
                np.testing.assert_array_equal(row, np.r_[i/30, np.zeros(36)])
            else:
                self.assertIsNone(row)

    def test_motion_in_court_bands_at_both_thresholds(self):
        camera = Camera()
        still, changed = frame(), frame()
        y = pixels(changed.planes[0])
        # Each 12 x 12 square occupies one pixel on the motion grid.
        for depth, delta in [(4, 12), (17, 13), (25, 35), (35, 36), (70, 40)]:
            y[12*depth:12*(depth+1), 720:732] += delta
        y[420:432, :12] = 255  # outside the court for this depth
        for i in range(10):
            row = camera.observe(i/30, still if i < 5 else changed)
        np.testing.assert_array_equal(row[2:12], [0, 0, 1, 0, 1, 0, 1, 1, 1, 1])
        self.assertFalse(row[12:].any())

    def test_ball_crossing_bright_background_and_stationary_rejection(self):
        bright = planes(frame(220))
        now = planes(frame(220, ball=(420, 210)))
        np.testing.assert_array_equal(blobs(now, bright)[:, 1:], [[420, 210]])
        self.assertEqual(blobs(now, now).shape, (0, 3))
        camera = Camera()
        for i in range(5):
            row = camera.observe(i/30, frame(ball=(410 + 6*i, 180 - 8*i)))
        self.assertEqual(row.shape, (37,))
        self.assertFalse(row[12:27].any())
        np.testing.assert_allclose(row[-5:], [10, 434, 148, 6, -8])

    def test_flight_corrects_for_elapsed_time_and_rejects_impossible_motion(self):
        def spot(x):
            return np.array([[50., x, 180.]])
        # Two intervals of 1/60 and 1/30 s, both at 300 px/s.
        np.testing.assert_allclose(flight(spot(400), spot(405), spot(415), 2, 1),
                                   [10, 415, 180, 10, 0])
        for previous, current in [(400, 400), (410, 400), (460, 520)]:
            self.assertFalse(flight(spot(400), spot(previous), spot(current), 1, 1).any())
        self.assertFalse(flight(spot(400), np.empty((0, 3)), spot(415), 1, 1).any())

    def test_invalid_clock_or_frame_does_not_discard_partial_batch(self):
        camera = Camera()
        image = frame()
        for i in range(4):
            camera.observe(i/30, image)
        for t in (-1, 0, .1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                camera.observe(t, image)
        for bad in (av.VideoFrame(960, 540, 'yuv420p'), av.VideoFrame(1920, 1080, 'nv12')):
            with self.assertRaises(ValueError):
                camera.observe(10, bad)
        np.testing.assert_array_equal(camera.observe(4/30, image), np.r_[4/30, np.zeros(36)])

    def test_missing_frames_restart_motion_flight_and_cadence(self):
        camera = Camera()
        for i in range(8):
            camera.observe(i/30, frame(ball=(410 + 6*i, 180)))
        still = frame(170)
        for i in range(10, 14):
            self.assertIsNone(camera.observe(i/30, still))
        np.testing.assert_array_equal(camera.observe(14/30, still), np.r_[14/30, 1, np.zeros(35)])

    def test_scene_cut_suppresses_transition_and_preserves_clock(self):
        camera = Camera()
        dark, light = frame(), frame(190)
        for i in range(10):
            row = camera.observe(i/30, dark if i < 5 else light)
        self.assertIsNone(row)
        for i in (9, 8):
            with self.assertRaises(ValueError):
                camera.observe(i/30, light)
        for i in range(10, 15):
            row = camera.observe(i/30, light)
        np.testing.assert_array_equal(row, np.r_[14/30, 1, np.zeros(35)])

    @patch('av.open')
    def test_video_only_and_no_decoding_future_frames(self, opened):
        clip = opened.return_value.__enter__.return_value
        stream = clip.streams.video[0]
        stream.base_rate = 30

        def frames():
            for i in range(5):
                image = frame()
                image.pts = 600 + i
                image.time_base = Fraction(1, 30)
                yield image
            self.fail('read past the first observation')

        clip.decode.return_value = frames()
        rows = observations('synthetic.mp4')
        self.addCleanup(rows.close)
        self.assertAlmostEqual(next(rows)[0], 4/30)
        clip.decode.assert_called_once_with(stream)

    @patch('av.open')
    def test_reject_unknown_rate_and_unusable_frames(self, opened):
        clip = opened.return_value.__enter__.return_value
        stream = clip.streams.video[0]
        for rate in (None, 25):
            stream.base_rate = rate
            with self.assertRaises(ValueError):
                next(observations('synthetic.mp4'))
        clip.decode.assert_not_called()
        stream.base_rate = 30
        for bad in (SimpleNamespace(is_corrupt=True, pts=0), SimpleNamespace(is_corrupt=False, pts=None)):
            clip.decode.return_value = [bad]
            with self.assertRaises(ValueError):
                next(observations('synthetic.mp4'))
