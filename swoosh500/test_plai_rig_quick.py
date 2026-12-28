"""Timing checks with generated bearings only, independent of PLAI labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_rig_quick import candidates, early_groups, merge, choose
from .test_plai_rig_bounce import sequence, bearing


def exchange(half=1, fps=30):
    packets = list(sequence(half, False, fps))
    for i, packet in enumerate(packets[1:]):
        t = packet['t']
        if .04 <= t <= .45:
            packet['candidates'] = [bearing(-half, k, t, i, .02+.95*t) for k in range(2)]
    return packets


def early(packets):
    with TemporaryDirectory() as folder:
        src = Path(folder)/'optic'
        src.write_text('\n'.join(map(json.dumps, packets)))
        return list(candidates(src))


class EarlyTests(unittest.TestCase):
    def test_exchange_and_real_arrival(self):
        for side, winner in ((-1, 'far'), (1, 'near')):
            for fps in (30, 50):
                data = exchange(side, fps)
                event, = early(data)
                self.assertEqual(event['side'], winner)
                self.assertEqual(event['evidence'], 'angular_double_bounce')
                self.assertAlmostEqual(event['t'], 1.8)
                self.assertFalse(event['scoreEligible'] or event['confirmed'])
                self.assertIn(event['availableAt'], [f['readyAt'] for f in data[1:]])

    def test_unfinished_prefix_and_unseen_suffix(self):
        frames = exchange()
        event, = early(frames)
        n = next(i for i in range(1, len(frames)) if frames[i]['readyAt'] == event['availableAt'])
        self.assertFalse(early(frames[:n]))
        self.assertEqual(early(frames[:n+1]), [event])
        for i, packet in enumerate(frames[n+1:], n+1):
            t = packet['t']
            packet['candidates'] = [bearing(-1, 0, t, i, t-4)]
        self.assertEqual(early(frames)[0], event)

    def test_no_reaction_vote_or_late_turn(self):
        group, = early_groups(iter(exchange()))
        group.update(evidence='low_after_return', side='near')
        late = dict(t=1.8, start=group['start'], evidence='angular_double_bounce',
                    availableAt=group['availableAt']+.01, firstTurn=1., side='far')
        self.assertEqual(choose(group, [late]), choose(group, []))
        self.assertFalse(early(list(sequence())))

    def test_no_revision_from_slower_lane(self):
        event, = early(exchange())
        other = dict(event, side='far', availableAt=event['availableAt']+3)
        self.assertEqual(merge([other], [event]), [event])

    def test_settled_low_exchange_and_late_arrival(self):
        for fps in (30, 50):
            data = exchange(1, fps)
            for i, packet in enumerate(data[1:]):
                t = packet['t']
                if t > .5:
                    packet['candidates'] = []
                if .7 < t < 1:
                    packet['candidates'] = [bearing(1, 0, t, i, .55-(t-.7))]
                if 1.4 <= t <= 2.1:
                    packet['candidates'] = [bearing(-1, 0, t, i, .26-.52*(t-1.4))]
            result, = early(data)
            self.assertEqual(result['evidence'], 'low_after_return')
            self.assertAlmostEqual(result['availableAt']-result['t'], 1.9)
            for packet in data[1:]:
                if packet['t'] > 3.7:
                    packet['readyAt'] += .14
            later, = early(data)
            self.assertAlmostEqual(later['availableAt']-result['availableAt'], .14)
            self.assertEqual(later['t'], result['t'])

    def test_bad_packets(self):
        frames = exchange()
        frames[1]['score'] = [1, 2]
        with self.assertRaises(ValueError):
            early(frames)
        frames = exchange()
        frames[30]['readyAt'] -= .4
        with self.assertRaises(ValueError):
            early(frames)
