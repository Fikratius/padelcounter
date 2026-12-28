import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .plai_interruptions import (DELAY, late_floor, net_stop, revise, rising_exit,
                                 run, side_fence, split_at_jump, weak_exchange)
from .plai_from_video import digest


def sample(x, y):
    return np.column_stack((np.arange(len(y))/30, np.broadcast_to(x, len(y)), y))


def call(end=1.):
    return dict(scoreEligible=False, t=end, availableAt=end+DELAY, side='far',
                margin=-.3, evidence='floor_hint')


def pixels(a):
    for t, x, y in a:
        frame = round(t*30)
        yield dict(frame=frame, x=x, y=y, readyFrame=frame+12,
                   provenance='source_candidate', scoreEligible=False)


class Interruptions(unittest.TestCase):
    def test_jump(self):
        a = sample([460, 462, 465, 700], [101, 103, 105, 280])
        self.assertEqual([len(p) for p in split_at_jump(a)], [3, 1])

    def test_net(self):
        a = sample(420, [75, 79, 84, 90, 99, 109, 119, 129, 138, 142, 145, 147])
        self.assertEqual(net_stop(a, 1.)[1], 'near')
        self.assertIsNone(net_stop(a[:-3], 1.))
        self.assertIsNone(net_stop(sample(420, np.arange(12)+135), 1.))

    def test_far_wall_veto(self):
        a = sample(np.r_[np.full(13, 619), np.linspace(619, 574, 12)],
                   np.r_[np.linspace(290, 134, 13), np.full(12, 101)])
        self.assertEqual(side_fence(a, .8, [])[1], 'far')
        self.assertIsNone(side_fence(a, .8, [dict(t=.4, bounceSide='far')]))

    def test_exit_requires_approach(self):
        a = sample(np.r_[np.full(9, 541), np.linspace(560, 645, 9)],
                   np.r_[np.full(9, 90), np.linspace(180, 88, 9)])
        self.assertEqual(rising_exit(a, .6)[1], 'far')
        self.assertIsNone(rising_exit(a[9:], .6))

    def test_floor_only_on_time(self):
        a = sample(390, 105+np.arange(60)%8)
        b = dict(t=1.4, bounceSide='far', availableAt=3.3, scoreEligible=False,
                 provenance='source_floor_candidate')
        self.assertEqual(late_floor(a, 1., [b])[1], 'near')
        rows = list(pixels(a))
        first, = revise([call()], rows, [b])
        self.assertEqual(first['side'], 'near')
        self.assertEqual(first['original'], call())
        self.assertEqual(first['availableAt'], call()['availableAt'])
        b['availableAt'] += .1
        self.assertEqual(list(revise([call()], rows, [b])), [call()])
        self.assertEqual(list(revise([call()], rows[:45], [])), [call()])

    def test_withhold_one_way_and_ignore_future(self):
        a = sample(434, np.r_[np.linspace(243, 81, 31), np.full(6, 210)])
        self.assertEqual(weak_exchange(a, call()), 'short_one_way')
        a = sample(434, np.r_[np.linspace(240, 80, 15), np.linspace(80, 238, 15)])
        self.assertIsNone(weak_exchange(a, call()))
        self.assertEqual(weak_exchange(a[:0], call()), 'no_motion')

    def test_out_of_order_and_confirmed(self):
        with self.assertRaises(ValueError):
            list(revise([call(), call()], [], []))
        with self.assertRaises(ValueError):
            list(revise([dict(call(), scoreEligible=True)], [], []))
        with self.assertRaises(ValueError):
            list(revise([call()], [], [dict(scoreEligible=True)]))

    def test_replay_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            paths = {}
            for name in ['events.jsonl', 'track.jsonl', 'bounces.jsonl']:
                (src/name).write_text(json.dumps(call()) if name.startswith('events') else '')
                paths[name] = digest(src/name)
            (src/'summary.json').write_text(json.dumps(dict(role='end_view_only',
                     scoreEligible=False, audioUsed=False, outputs=paths)))
            summary = run(src, src/'audit', sustained=True)
            self.assertFalse(summary['scoreEligible'])
            self.assertEqual(summary['withheld'], 1)
            self.assertEqual(summary['calls'], 0)
            (src/'events.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                run(src, src/'invalid')
