"""Local checks with synthetic pixels only; do not need the WPT files."""
import json
import unittest
from fractions import Fraction
from unittest.mock import patch

import av
import numpy as np
import torch

from . import experiment as ex


def frame(i):
    image = av.VideoFrame(1920, 1080, 'yuv420p')
    image.pts = i * 512
    image.time_base = Fraction(1, 15360)
    for channel, plane in enumerate(image.planes):
        np.frombuffer(plane, np.uint8).fill(50 * channel + i)
    return image


class PixelTests(unittest.TestCase):
    def test_no_target_or_middle_labels_in_proposals(self):
        a = np.arange(22, dtype=np.float32).reshape(11, 2) + 500
        x, ids = ex.history(a, 0, 11)
        self.assertEqual(ids.tolist(), [10])
        np.testing.assert_equal(x[0], a[:8])
        a[8:10] = np.nan
        a[10] += 200
        other, ids = ex.history(a, 0, 11)
        np.testing.assert_equal(ex.proposals(x), ex.proposals(other))
        a[3] = np.nan
        self.assertEqual(len(ex.history(a, 0, 11)[1]), 0)
        self.assertLessEqual(max(b for a, b in ex.TRAIN), min(a for a, b in ex.VAL))
        start = ex.VAL[0][0]
        _, ids = ex.history(np.ones((start+16, 2)), start, start+16)
        self.assertEqual(ids[0], start + 10)
        self.assertEqual(ex.disjoint(np.array([10, 11, 20, 21, 31, 32])).tolist(),
                         [True, False, False, True, False, True])

    def test_chroma_alignment_pooling_and_padding(self):
        f = frame(4)
        y = np.frombuffer(f.planes[0], np.uint8).reshape(-1, f.planes[0].line_size)
        y[:2, :2] = [[0, 2], [6, 8]]
        p = ex.crop(f, [-2, -2])
        self.assertEqual(p.shape, (48, 48, 3))
        np.testing.assert_equal(p[0], 128)
        np.testing.assert_equal(p[:, 0], 128)
        np.testing.assert_equal(p[1, 1], [4, 54, 104])
        np.testing.assert_equal(ex.crop(f, [1918, 1078])[-1, -1], 128)
        with self.assertRaises(ValueError):
            ex.crop(f, [1, 0])
        with self.assertRaises(ValueError):
            ex.crop(av.VideoFrame(960, 540, 'yuv420p'), [0, 0])

    @patch.object(ex.av, 'open')
    def test_target_and_old_pixels_only_and_strict_time(self, op):
        video = op.return_value.__enter__.return_value
        s = unittest.mock.Mock(average_rate=30, start_time=0, frames=11,
                                time_base=Fraction(1, 15360))
        video.streams.video = [s]
        video.decode.return_value = map(frame, (6, 7, 8, 9, 10))
        args = ('fake', 11, [10], [[60, 40]])
        sample = ex.patches(*args)
        np.testing.assert_equal(sample[0, 0, 0], [10, 60, 110, 7, 57, 107])
        for missing in [(7, 8, 10), (7, 8, 8, 9, 10), (7, 8, 9)]:
            video.decode.return_value = map(frame, missing)
            with self.assertRaises(ValueError):
                ex.patches(*args)
        s.frames = 12
        with self.assertRaises(ValueError):
            ex.patches(*args)

    def test_unavailable_hints_and_fallback_in_denominator(self):
        data = dict(hint=np.array([[50, 50], [50, 50], [-1, 3], [50, 50], [50, 50]]),
                    valid=np.array([True, True, False, True, True]),
                    origins=np.zeros((5, 2), int), truth=np.array([[25, 25], [50, 50],
                    [1, 1], [50, 50], [50, 50]]))
        loc = (np.array([[26, 26], [10, 10], [2, 2], [10, 10], [-5, 10]]),
               np.array([.9, .9, .9, .05, .9]))
        result = ex.metrics(data, loc, .1)
        self.assertEqual([result[k] for k in ('n', 'valid', 'refined', 'gained10', 'lost10')],
                         [5, 4, 2, 1, 1])
        self.assertEqual(result['combined']['within10'], 3)
        missing = ex.metrics(data, loc, .1, np.zeros(5, dtype=bool))
        self.assertEqual(missing['n'], 0)
        self.assertIsNone(missing['prior']['p90ValidPx'])
        self.assertEqual(ex.bins(np.array([[0, 0], [95.9, 95.9], [-.1, 0], [96, 96]])).tolist(),
                         [0, 575, 576, 576])

    def test_frozen_model_and_held_out_artifacts(self):
        path = ex.DIR / 'refiner.json'
        model = json.loads(path.read_text())
        self.assertFalse(model['scoreEligible'])
        net = ex.load_model(model)
        offset, prob = ex.localize(net, torch.full((1, 48, 48, 6), 128, dtype=torch.uint8))
        self.assertTrue(((offset >= 0) & (offset < 96)).all())
        self.assertTrue(0 <= prob[0] <= 1)
        with self.assertRaises(ValueError):
            ex.load_model(dict(model, scoreEligible=True))
        for name, game in [('training', 'F'), ('evaluation', 'M')]:
            report = json.loads((ex.DIR / (name + '.json')).read_text())
            self.assertFalse(report['scoreEligible'])
            self.assertEqual(report['weightsSha256'], ex.sha(path))
            self.assertEqual(report['proposalSha256'], ex.sha(ex.BASE))
            self.assertEqual(report['videoSha256'], ex.VIDEO_SHA[game])
            self.assertEqual(report['game'], 'Final' + game)
        for r in [report['all'], report['disjoint'], report['shiftedRoiControl']]:
            self.assertEqual(r['prior']['within10']+r['gained10']-r['lost10'],
                             r['combined']['within10'])
        self.assertEqual(sum(r['n'] for r in report['byStart'].values()), report['all']['n'])
        self.assertEqual(report['all']['prior'], report['shiftedRoiControl']['prior'])


if __name__ == '__main__':
    unittest.main()
