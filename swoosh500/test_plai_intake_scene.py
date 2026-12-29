"""Offline tests. Only static court marks and synthetic clocks/pixels."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import plai_intake_scene as adapter


def intake(continuous=True):
    length = 2400 if continuous else 480
    ticks = np.ceil(np.arange(length)*30/8)
    ms = np.rint(ticks*1000/30).astype(int)
    clips = [dict(start=start, firstFrame=i*length, ptsMs=(start*1000+ms).tolist())
             for i, start in enumerate([200] if continuous else [200, 480, 760])]
    return dict(audioUsed=False, training=False, automaticLabels=False, clips=clips,
                downloaded=True, maskedSamples=length*len(clips))


class TestIntakeScene(unittest.TestCase):
    def test_nonadjacent_and_continuous_clocks(self):
        for continuous, lengths in ((True, (2400,)), (False, (480,)*3)):
            report = intake(continuous)
            report['distinctStates'] = 500
            clips, counts = adapter.clocks(report)
            self.assertEqual(counts, lengths)
            self.assertTrue(all(set(c) == {'ptsMs'} for c in clips))
            self.assertEqual(clips[0]['ptsMs'][1], 200133)
        for key, value in [('audioUsed', True), ('automaticLabels', True), ('training', True),
                           ('maskedSamples', 1440), ('clips', [])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapter.clocks(dict(intake(), **{key: value}))

    def test_reject_wrong_pts_or_clip_joins(self):
        for change in ('overlap', 'wrong_frame', 'missing_pts', 'uneven', 'rounded', 'duplicate'):
            report = intake(False)
            clip = report['clips'][1]
            if change == 'overlap':
                clip.update(start=200, ptsMs=report['clips'][0]['ptsMs'])
            elif change == 'wrong_frame':
                clip['firstFrame'] = 481
            elif change == 'missing_pts':
                clip['ptsMs'].pop(300)
            elif change == 'uneven':
                clip['ptsMs'][4] += 5
            elif change == 'rounded':
                clip['ptsMs'] = list(range(480000, 540000, 125))
            else:
                clip['ptsMs'][30] = clip['ptsMs'][29]
            with self.subTest(change=change), self.assertRaises(ValueError):
                adapter.clocks(report)

    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV required')
    def test_external_marks_and_geometry_gates(self):
        marks = adapter.sparse.MARKS.copy()
        marks[:, 3] += 2
        camera, rms = adapter.geometry(marks.tolist())
        self.assertLess(rms, 5)
        self.assertFalse(np.allclose(camera.center, adapter.sparse.geometry()[0].center))
        for invalid in (marks[:4], marks[:7], np.repeat(marks[:1], 8, axis=0), marks*float('nan')):
            with self.assertRaises(ValueError):
                adapter.geometry(invalid)
        marks[0, 3:] = [150, 50]
        with self.assertRaises(ValueError):
            adapter.geometry(marks)

    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV required')
    def test_adjacent_evidence_across_background_refresh_only(self):
        def frames(_, count):
            return (np.array([i]) for i in range(count))

        def dots(a, b, c, bg):
            return [int(a[0]), int(b[0]), int(c[0]), int(bg[0])]

        with patch.object(adapter.sparse, '_decode', frames), \
                patch.object(adapter.sparse, '_people', lambda *_: []), \
                patch.object(adapter.sparse, '_dots', dots):
            single, = adapter.sparse.observations(None, None, 0, (2400,), lambda *args: args[-1])
            self.assertEqual(single[2][479][:3], [478, 479, 480])
            self.assertEqual(single[2][480][:3], [479, 480, 481])
            self.assertNotEqual(single[2][479][-1], single[2][480][-1])
            self.assertEqual(single[2], single[3])
            for _, _, rows, patches, people in adapter.sparse.observations(None, None, 0, (480,)*3, lambda *args: args[-1]):
                self.assertEqual([len(rows), len(patches), len(people)], [480]*3)
                self.assertEqual((rows[0], rows[-1]), ([], []))

    def test_prior_and_conservative_grids_reach_the_last_minute(self):
        clip = intake()['clips'][0]
        t = (np.asarray(clip['ptsMs'])-200000)/1000.
        keep = {2398: [5., 4., 1.], 2399: [5., 5., 1.]}
        grid, origin = adapter.recovery.expand(t, keep, length=2400)
        self.assertEqual(len(grid), 9000)
        ticks = np.rint(t*30).astype(int)
        origin[ticks[-1]] = 'gravity_anchor'
        origin[ticks[-2]] = 'bearing_with_depth_prior'
        # Even a bridged missing exposure cannot become a measured position.
        origin[ticks[0]] = 'one_missed_exposure'
        grid[0][1] = [5., 1., 1.]
        coverage = dict(sourceFrames=2400, sourcePositions=2, gravityAnchors=1,
                        estimatedDepths=1, peopleCounts=[2400, 0, 0, 0, 0])
        raw = adapter.source_samples(dict(positions=grid, provenance=origin, coverage=coverage), clip)
        self.assertIsNone(raw['positions'][0][1])
        self.assertEqual(raw['positions'][-1], [t[-1], keep[2399]])
        self.assertEqual(raw['provenance'][-1], 'gravity_anchor')
        self.assertIsNone(grid[-1][1])
        conservative, _ = adapter.sparse._grid(t, keep, [], count=9000)
        self.assertEqual(conservative[ticks[-1]][1], keep[2399])

    def test_new_configs_require_independent_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'prior.json'
            pins = dict(montageSha256='test', intakeSha256='pinned')
            path.write_text(json.dumps(dict(montageSha256='test')))
            with self.assertRaises(ValueError):
                adapter.load_prior(path, pins, {})

    def test_pins_fail_before_decode_and_after_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            movie, report, marks, out = (folder/name for name in ('court.mp4', 'intake', 'marks', 'out'))
            movie.write_bytes(b'silent')
            report.write_text(json.dumps(intake()))
            pins = dict(montageSha256=hashlib.sha256(movie.read_bytes()).hexdigest(),
                        intakeSha256=hashlib.sha256(report.read_bytes()).hexdigest(), marks=[])
            with patch.object(adapter.sparse, 'observations') as observe:
                for extra in (dict(montageSha256='wrong'), dict(intakeSha256='wrong'), dict(winner=1)):
                    marks.write_text(json.dumps(dict(pins, **extra)))
                    with self.assertRaises(ValueError):
                        adapter.run(movie, report, marks, out)
                observe.assert_not_called()
            marks.write_text(json.dumps(pins))

            def blank(*args, local_colour=False):
                yield None, 1., [[]]*2400, [], [[]]*2400

            with patch.object(adapter, 'geometry', return_value=(None, 1.)), \
                    patch.object(adapter.sparse, 'observations', blank):
                result, = adapter.run(movie, report, marks, out)
                self.assertEqual(result['renderFrames'], 9000)
                scene = json.loads((out/'clip-0-30hz.json').read_bytes())
                self.assertEqual((scene['offset'], scene['end']), (200, 300))
                self.assertEqual(scene['montageSha256'], pins['montageSha256'])
                self.assertTrue(scene['overlayMasked'] and scene['wallMasked'])
                self.assertFalse(scene['scoreEligible'] or scene['physicalCapture'] or scene['audioUsed'])
                with self.assertRaises(FileExistsError):
                    adapter.run(movie, report, marks, out)

            def changed(*args, local_colour=False):
                yield from blank()
                movie.write_bytes(b'other')

            with patch.object(adapter, 'geometry', return_value=(None, 1.)), \
                    patch.object(adapter.sparse, 'observations', changed), self.assertRaises(ValueError):
                adapter.run(movie, report, marks, folder/'changed')
            self.assertFalse((folder/'changed').exists())

    @unittest.skipUnless(importlib.util.find_spec('av'), 'PyAV required')
    def test_montage_rejects_audio_masks_clock_and_truncation(self):
        from types import SimpleNamespace

        def read(left=0, right=0, streams=1, time=0, count=1):
            array = np.zeros((540, 960, 3), np.uint8)
            array[:145, :330] = left
            array[:74, 634:] = right
            array[152, 336] = array[82, 623] = array[153, 623] = 255
            frame = SimpleNamespace(width=960, height=540, time=time,
                                    to_ndarray=lambda **kwargs: array)
            with patch('av.open') as opener:
                reader = opener.return_value.__enter__.return_value
                reader.streams.video = [object()]
                reader.streams.__len__.return_value = streams
                reader.decode.return_value = [frame]
                return list(adapter.sparse._decode(Path('court.mp4'), count))

        frame, = read()
        self.assertEqual(frame[152, 336].sum()+frame[82, 623].sum(), 0)
        self.assertEqual(frame[153, 623].sum(), 765)
        for args in (dict(left=255), dict(right=255), dict(streams=2),
                     dict(time=.125), dict(time=None), dict(count=2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                read(**args)

    def test_two_confident_dots_cannot_drag_an_unrelated_endpoint(self):
        class Votes:
            def predict_proba(self, features):
                return np.asarray([[1-p, p] for p in features])

        times = np.array([0., .133, .267])
        dots = [[(90., 370.+72*t, 100.+400*t)] for t in times]
        for probability in (0., .25, .5, .95):
            features = [[1.], [1.], [probability]]
            old = adapter.recovery.trajectories(times, dots, features, Votes())
            new = adapter.recovery.trajectories(times, dots, features, Votes(), require_majority=True)
            self.assertEqual(set(old), {0, 1, 2})
            self.assertEqual(set(new), {0, 1, 2} if probability > .5 else {0, 1})


class LocalHighlights(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
    def test_hot_court_does_not_hide_faint_yellow_dot(self):
        from .plai_sparse_scene import _dots
        bg = np.full((540, 960, 3), (70, 60, 135), dtype=np.uint8)
        frame = bg.copy()
        frame[110:113, 448:451] = (115, 150, 215)
        self.assertFalse(_dots(bg, frame, bg, bg))
        hits = _dots(bg, frame, bg, bg, local_colour=True)
        self.assertEqual(len(hits), 1)
        self.assertFalse(_dots(frame, frame, bg, bg, local_colour=True))
        grey = np.full_like(bg, 65)
        self.assertFalse(_dots(grey, frame, grey, grey, local_colour=True))
