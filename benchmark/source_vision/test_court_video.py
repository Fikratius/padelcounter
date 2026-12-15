"""Pixel isolation and replay availability controls for the end-camera preset."""
import unittest
from unittest.mock import patch

import av
import numpy as np

from court_video import planes, transients


class CourtVideo(unittest.TestCase):
    def test_mask_is_applied_to_all_planes_before_resize(self):
        def sample(value):
            frame = av.VideoFrame(1920, 1080, 'yuv420p')
            for plane in frame.planes:
                data = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
                data[:] = 70
                data[:int(.23 * plane.height), :int(.3 * plane.width)] = value
            return planes(frame)
        for a,b in zip(sample(0), sample(255)):
            np.testing.assert_array_equal(a,b)

    def test_loud_future_cannot_erase_a_replay_peak(self):
        samples = np.zeros(48000, dtype='<i2')
        samples[8000:8080:2] = 9000
        samples[16000::2] = 22000
        with patch('court_video.subprocess.check_output', return_value=samples.tobytes()):
            replay = transients('mock', 0, 3, progressive=True)
        self.assertEqual(replay[0], [1, [[.5, 9000]]])
        self.assertEqual(replay[-1], [3, []])


if __name__ == '__main__':
    unittest.main()
