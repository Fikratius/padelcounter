"""Tests for renderer alignment and the forecast/scene boundary."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_ray_eval import evaluate
from .plai_ray_range import forecast
from .test_plai_ray_range import position, stream


class RayEvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src, self.pred, self.scene = (Path(folder.name)/name
                                          for name in ('optical', 'range', 'scene'))

    def prepare(self, fps):
        packets = stream(fps, baseline=.3)
        packets[fps//5]['candidates'].pop()
        header = dict(schema='swoosh-rays-v1', start=0, fps=fps)
        self.src.write_text(''.join(json.dumps(p)+'\n' for p in [header, *packets]))
        self.pred.write_text(''.join(json.dumps(q)+'\n' for q in forecast(packets)))
        offset = .066 if fps == 30 else 0.
        points = [[offset+p['t'], position(p['t'], 1).tolist()] for p in packets]
        points[2][1] = None
        self.scene.write_text(json.dumps(dict(source='PLAI', synthetic=True, scoreEligible=False,
                                              physicalCapture=False, start=0., end=.5, positions=points)))

    def check_metrics(self, mode):
        report = evaluate(self.src, self.pred, self.scene, mode)
        self.assertFalse(report['scoreEligible'])
        self.assertEqual(report['frames']-1, report['renderedFrames'])
        self.assertEqual(report['tracker']['noRenderedBall'], 1)
        self.assertEqual(report['sharedPair']['matched'], report['sharedTracker']['matched'])
        self.assertEqual(report['tracker']['matched'],
                         report['additional']['matched'] + report['sharedPair']['matched'])
        self.assertEqual(report['tracker']['error3dM']['p90'], 0.)
        self.assertEqual(report['monoTarget']['matched'], 1)
        self.assertTrue(report['tracker']['velocity']['correctDirections'])

    def test_source_pts_offset_does_not_shift_direct_indices(self):
        self.prepare(30)
        self.check_metrics('direct')

    @unittest.skipUnless(find_spec('cv2'), '50 Hz renderer requires OpenCV')
    def test_interpolated_render_clock(self):
        self.prepare(50)
        self.check_metrics('interpolated')

    def test_replay_before_scene_read(self):
        self.prepare(30)
        self.scene.unlink()
        self.pred.write_text(self.pred.read_text().replace('"side": 1', '"side": -1'))
        with self.assertRaisesRegex(ValueError, 'forecast'):
            evaluate(self.src, self.pred, self.scene, 'direct')

    def test_missing_packet_and_wrong_mode(self):
        self.prepare(30)
        with self.assertRaisesRegex(ValueError, 'clock'):
            evaluate(self.src, self.pred, self.scene, 'interpolated')
        lines = self.src.read_text().splitlines(keepends=True)
        del lines[2]
        self.src.write_text(''.join(lines))
        with self.assertRaisesRegex(ValueError, 'clock'):
            evaluate(self.src, self.pred, self.scene, 'direct')

    def test_cannot_use_real_or_eligible_scene(self):
        self.prepare(30)
        data = json.loads(self.scene.read_text())
        data['physicalCapture'] = True
        self.scene.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            evaluate(self.src, self.pred, self.scene, 'direct')


if __name__ == '__main__':
    unittest.main()
