"""Tests for provisional four-camera calls on a sparse, time-limited replay."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import plai_net_flight as net
from .test_plai_twin_gap import frame


def flight(sign=1):
    ts = np.arange(60, 81) / 50
    return np.column_stack([ts, sign*(2+3*ts), ts*0, ts*.5])


def forecasts(n=31):
    return [dict(estimateAt=i/5, availableAt=i/5+2.94,
                 nearProbability=.5, scoreEligible=False) for i in range(n)]


class NetFlightTests(unittest.TestCase):
    def test_no_end_without_full_quiet_window(self):
        obs = flight()
        self.assertEqual(list(net.segments(obs, 4.39)), [])
        self.assertEqual(list(net.segments(obs, 4.41)), [1.6])
        self.assertEqual(list(net.segments(obs[:4], 10)), [])
        obs[:, 1:] = 0
        self.assertEqual(list(net.segments(obs, 10)), [])

    def test_mirror_and_late_rays(self):
        dense = forecasts()
        for sign, expected in [(1, 'near'), (-1, 'far')]:
            obs = flight(sign)
            item, = net.combine([], dense, obs, 9)
            self.assertEqual(item['side'], expected)
            self.assertFalse(item['scoreEligible'])
            self.assertTrue(item['flight'])
            horizon = item['availableAt']
            self.assertGreaterEqual(horizon, item['t'] + 2.76)
            early = [r for r in dense if r['availableAt'] <= horizon]
            self.assertEqual([item], list(net.combine([], early, obs, horizon)))
            later = flight(-sign)
            later[:, 0] += 4
            full = list(net.combine([], dense, np.vstack([obs, later]), 9))
            self.assertEqual(full[0], item)

    def test_non_overlapping_calls_and_abstention(self):
        ev = dict(t=1.7, availableAt=6.24, nearProbability=.5, scoreEligible=False)
        first, = net.combine([ev], forecasts(), flight(), 9)
        self.assertTrue(first['flight'])
        control, = net.combine([ev], forecasts(), flight(), 9, reactions_only=True)
        self.assertFalse(control['flight'])
        other, = net.combine([ev], forecasts(), np.empty((0, 4)), 9)
        self.assertIsNone(other['side'])

    def test_abort_if_time_or_inputs_are_invalid(self):
        for d in [forecasts()[::2], forecasts() + [forecasts()[0]],
                  [dict(forecasts()[0], scoreEligible=True)], []]:
            with self.assertRaises(ValueError):
                list(net.combine([], d, flight(), 9))
        with self.assertRaises(ValueError):
            list(net.combine([], forecasts(), flight(), 5))
        with self.assertRaises(ValueError):
            list(net.combine([], forecasts(), flight()[::-1], 9))

    def test_require_real_stereo(self):
        h = dict(schema='swoosh-rays-v1', clockId='twin-pixels', fps=50, start=0, mountSide=1)
        frames = [dict(frame(i, (0,) if i == 2 else (0, 1)), readyAt=i/50+.36)
                  for i in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'optical.jsonl'
            def save():
                path.write_text('\n'.join(map(json.dumps, [h]+frames)))
            save()
            rows, _ = net.measured(path)
            self.assertEqual(len(rows), 4)
            frames[0]['candidates'][0]['provenance'] = 'guess'
            save()
            with self.assertRaises(ValueError):
                net.measured(path)

    def test_coverage_is_inclusive_but_never_uses_future_points(self):
        from .plai_net_coverage import measure
        times = [1., 2., 3., 4.]
        rays = [(1, 40), (-1, 60), (1, 149), (1, 201)]
        report = measure(times, rays, [rays[0], rays[1], rays[-1]])
        self.assertEqual(report['200'], dict(stereo=1, raysOnly=1, empty=2))
        self.assertEqual(report['800'], dict(stereo=2, raysOnly=1, empty=1))
        self.assertIsNone(measure(times, [], [])['medianGapSeconds'])
        with self.assertRaises(ValueError):
            measure([1., 1.], rays, [])
