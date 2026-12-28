"""Tiny controls for the offline render boundary and the pixel-only detector.

No video encoding, learned model, private recordings or reference data needed.
The Node integration test starts from fabricated detector observations.
"""
import importlib.util
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import plai_rig_pixels as pixels

HAS_VIDEO = all(importlib.util.find_spec(module) for module in ('av', 'cv2'))
if HAS_VIDEO:
    from . import plai_quartet as quartet
    from benchmark.twin.optics import Rig


def example(fps=30, count=12):
    width = 640 if fps == 30 else 1280
    meta = dict(width=width, height=width*5//8, fps=fps, count=count, mount=1,
                synthetic=True, physicalCapture=False)
    record = dict(id='pixels', fps=fps, mount=1, synthetic=True, confirmed=False,
                  scoreEligible=False, frames=[[[-1., -1., 0.] for _ in range(4)]
                                               for _ in range(count)])
    return meta, record


class SupportTests(unittest.TestCase):
    def test_causal_support_is_per_camera_and_time_limited(self):
        for fps, last in ((30, 2), (50, 4)):
            with self.subTest(fps=fps):
                meta, record = example(fps)
                raw = record['frames']
                raw[0][0] = [.3, .4, .5]
                raw[1][0] = [.31, .4, .99]
                raw[2][1] = [.32, .4, .5]
                for i in range(2, last+3):
                    raw[i][0] = [.31+.01*i, .4, .5]
                result = pixels.support(record, meta)
                out = result['frames']
                self.assertEqual(out[0][0][2], 0.)  # no support from the future
                self.assertEqual(out[2][1][2], 0.)  # unrelated lens
                self.assertEqual(out[1+last][0], raw[1+last][0])
                self.assertEqual(out[2+last][0][2], 0.)  # weak locks cannot propagate
                self.assertEqual(raw[0][0][2], .5)
                with self.assertRaises(ValueError):
                    pixels.support(result, meta)

    def test_bound_on_normalised_speed_and_stationary_background(self):
        for fps in (30, 50):
            meta, record = example(fps)
            record['frames'][0] = [[.2, .2, .99] for _ in range(4)]
            record['frames'][1] = [[.2+v/(1280*fps), .2, .5] for v in (0, 100, 3900, 4100)]
            out = pixels.support(record, meta)
            self.assertEqual([p[2] for p in out['frames'][1]], [0., .5, .5, 0.])

    def test_incompatible_inputs_rejected(self):
        meta, record = example()
        for change in (dict(fps=50), dict(mount=-1), dict(id='truth'), dict(frames=[]),
                       dict(scoreEligible=True)):
            with self.assertRaises(ValueError):
                pixels.support(dict(record, **change), meta)
        with self.assertRaises(ValueError):
            pixels.support(record, dict(meta, height=800))
        for point in ([1.01,.1,.5], [0.,0.,-1.], [0.,0.,float('nan')]):
            record['frames'][0][0] = point
            with self.assertRaises(ValueError):
                pixels.support(record, meta)

    def test_no_extra_input_or_reused_output(self):
        with TemporaryDirectory() as temp, patch.object(pixels.subprocess, 'run') as process:
            root = Path(temp)/'pixels'
            root.mkdir()
            for name in ('C1.mp4','C2.mp4','C3.mp4','C4.mp4','clock.json','video.json','truth.json'):
                (root/name).touch()
            with self.assertRaises(ValueError):
                pixels.pixels(root, Path(temp)/'out')
            (root/'truth.json').unlink()
            with self.assertRaises(ValueError):
                pixels.pixels(root, Path(temp)/'out', start=-.1)
            with self.assertRaises(ValueError):
                pixels.pixels(root, root)
            process.assert_not_called()


@unittest.skipUnless(HAS_VIDEO, 'Renderer imports require PyAV and OpenCV')
class QuartetTests(unittest.TestCase):
    def setUp(self):
        self.pts = [.066+i/30 for i in range(30)]
        self.scene = dict(source='PLAI', physicalCapture=False, synthetic=True, offline=True,
                          scoreEligible=False, positions=[[t, None] for t in self.pts],
                          winner='untrusted', events=[dict(t=.3, kind='point')])
        self.scene['positions'][8][1] = [3., 4., .7]

    def test_only_observed_people_and_no_duplicate_y_flip(self):
        header = dict(schema='swoosh-rays-v1', clockId='twin-pixels', mountSide=1,
                      fps=50, start=.066)
        frame = dict(t=.066, players=dict(players=[dict(xy=[2.,4.],observed=True),
                                                   dict(xy=[8.,16.],observed=True),
                                                   dict(xy=[6.,8.],observed=False)]))
        stream = StringIO('\n'.join(json.dumps(row) for row in [header,frame,dict(t=.086)]))
        people = quartet.roster(stream)
        self.assertEqual(people, [[.066, [[2.,4.], [8.,16.]]]])
        prepared = quartet.prepare(self.scene, people)
        self.assertIn([2.,4.], prepared['feet'][0])
        self.assertIn([8.,16.], prepared['feet'][0])
        self.assertNotIn([6.,8.], prepared['feet'][0])
        self.assertTrue(all(y == 10 for x,y in prepared['feet'][-1]))
        self.assertEqual(prepared['fps'], 30)
        self.assertEqual(prepared['xyz'], [p for t,p in self.scene['positions']])
        self.assertFalse(prepared['events'])
        self.assertIsNone(prepared['winner'])
        self.assertFalse(prepared['scoreEligible'])

    def test_bad_player_or_scene_clock_and_source_flags(self):
        header = dict(schema='swoosh-rays-v1', clockId='twin-pixels', mountSide=1, fps=50, start=0.)
        with self.assertRaises(ValueError):
            quartet.roster(StringIO(json.dumps(header)+'\n{"t":0.02}'))
        for change in (dict(scoreEligible=True), dict(physicalCapture=True), dict(offline=False),
                       dict(positions=[[i/8, None] for i in range(30)])):
            with self.assertRaises(ValueError):
                quartet.prepare(dict(self.scene, **change), [])

    def test_private_scene_never_linked_into_detector_directory(self):
        def simulated(root, scene, **settings):
            self.assertEqual(settings['width'], 640)
            self.assertEqual(settings['mount'], 1)
            root.mkdir()
            for name in quartet.FILES:
                (root/name).write_bytes(b'test')
            (root/'truth.json').write_text('private')

        with TemporaryDirectory() as temp, patch.object(quartet, 'render_episode', simulated):
            source, dest = Path(temp)/'scene.json', Path(temp)/'result'
            source.write_text(json.dumps(dict(self.scene, people=[])))
            quartet.render(source, dest)
            self.assertEqual({p.name for p in (dest/'pixels').iterdir()},
                             {'C1.mp4','C2.mp4','C3.mp4','C4.mp4','video.json','clock.json'})
            self.assertFalse(json.loads((dest/'render.json').read_text())['scoreEligible'])

    @unittest.skipUnless(shutil.which('node'), 'Node needed for stream conversion')
    def test_stream_uses_normalised_bearings_and_fixed_publication_deadline(self):
        for fps in (30, 50):
            meta, record = example(fps, 15)
            cameras = Rig(width=meta['width'], height=meta['height']).channels()
            meta['cameras'] = [c.spec() for c in cameras]
            record['frames'] = [[[.59,.51,.99]]*4 for _ in range(meta['count'])]
            clocks = [[[i/fps, i/fps+.03, True] for i in range(meta['count'])] for _ in range(4)]
            clocks[0][2][2] = False
            clocks[1][2][1] += .3
            start = 594.032
            with TemporaryDirectory() as temp:
                root = Path(temp)
                (root/'pixels').mkdir()
                for name, data in [('pixels/video.json',meta),('pixels/clock.json',clocks),
                                   ('tracks.jsonl',record),('feet.json',[])]:
                    (root/name).write_text(json.dumps(data))
                lines = subprocess.check_output([
                    'node', pixels.ROOT/'benchmark/twin/net-stream.js', root,
                    str(start), '1', '0', 'test-rig'], text=True).splitlines()
            header, *packets = map(json.loads, lines)
            self.assertEqual(header['fps'], fps)
            self.assertEqual(len(packets), meta['count']-round(.2*fps)+1)
            self.assertFalse(packets[0]['candidates'])
            self.assertEqual(len(packets[1]['candidates']), 4)
            self.assertEqual(len(packets[2]['candidates']), 2)
            for i, packet in enumerate(packets):
                self.assertAlmostEqual(packet['t'], start+i/fps)
                self.assertAlmostEqual(packet['readyAt'], start+i/fps+.2)
            first = packets[1]['candidates'][0]
            ray = np.array(cameras[0].unproject(.59*meta['width'],.51*meta['height']))
            np.testing.assert_allclose(first['direction'], ray[[1,0,2]]/np.linalg.norm(ray))
            self.assertEqual(set(first), {'camera','side','origin','direction','angularSigma',
                                          'observationId','provenance','readyAt'})


if __name__ == '__main__':
    unittest.main()
