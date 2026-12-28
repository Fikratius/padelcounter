"""Synthetic projection, frame selection and missing-observation tests."""
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from .plai_mosaic import _frames, center, encode, observations


LENS = dict(f=[0, 1, 0], r=[1, 0, 0], up=[0, 0, 1], fx=220, fy=200, k1=-.01)


class Camera:
    n = -1

    def grab(self):
        self.n += 1
        return True

    def retrieve(self):
        return True, np.full((400, 640, 3), self.n*30, np.uint8)


class MosaicTests(unittest.TestCase):
    def test_projection(self):
        self.assertEqual(center(LENS, [1, 0, 0]), (320, 200))
        self.assertEqual(center(LENS, [1, .5, .5]), (429, 100))
        self.assertIsNone(center(LENS, [-1, 0, 0]))
        self.assertIsNone(center(LENS, [1, 4, 0]))

    def test_only_current_observations_in_the_correct_quadrant(self):
        cameras = [dict(LENS, name=f'C{i+1}', id=str(i)) for i in range(4)]
        rays = [dict(camera='3', direction=[1, 0, 0])]
        caps = [Camera() for _ in cameras]
        output = io.BytesIO()
        _frames(cameras, caps, [rays, rays, [], []], output)
        raw = np.frombuffer(output.getvalue(), np.uint8).reshape(2, 1200, 1280)
        first, second = [cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420) for frame in raw]
        self.assertGreater(first[600, 972, 2], 180)
        self.assertLess(first[200, 332, 2], 10)
        self.assertLess(abs(int(second[600, 972, 2])-60), 5)
        self.assertEqual([c.n for c in caps], [3]*4)

    def test_clocks_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'optical.jsonl'
            head = dict(schema='swoosh-rays-v1', clockId='twin-pixels', fps=30,
                        mountSide=1, start=5.)
            row = dict(t=5., candidates=[{'camera':'1:1'}])
            path.write_text(json.dumps(head)+'\n'+json.dumps(row)+'\n')
            self.assertEqual(observations(path, 6), [row['candidates']]+[[]]*5)
            with self.assertRaises(ValueError):
                observations(path, 10)
            with self.assertRaises(FileExistsError):
                encode(Path(tmp), path, path)
            path.write_text(json.dumps(head)+'\n'+json.dumps(dict(row, t=5.1)))
            with self.assertRaises(ValueError):
                observations(path, 6)


if __name__ == '__main__':
    unittest.main()
