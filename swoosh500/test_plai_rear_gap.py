"""Synthetic rear-court flights only. No footage, match times or outcomes."""
import unittest

import numpy as np

from swoosh500.plai_flash_scene import project
from swoosh500.plai_rear_gap import audit, calibrate, RADIUS, trajectory


def flight(order, delay=.16):
    frames = np.arange(2, 44)
    times = (frames - 20) / 30
    params = np.array([0., delay, 5.4, 1.4, -9., -4.2, .78, .77, .88, .2, .05, .3])
    world = trajectory(params, times, order)
    image = project(calibrate(), world)
    # Emulate only the actual field of view. Never pass hidden positions.
    valid = (image[:, 1] < 540) & (image[:, 1] >= 0) & (world[:, 2] >= RADIUS)
    return [dict(frame=int(i), t=i/30, readyFrame=int(i+12), x=x, y=y,
                 provenance='source_candidate', scoreEligible=False)
            for i, (x, y) in zip(frames[valid], image[valid])]


class RearGapTests(unittest.TestCase):
    def test_collisions_are_continuous_and_reverse_the_normal_velocity(self):
        params = np.array([0., .12, 5., 0., -8., -4., .76, .71, .92, 0., 0., .32])
        dt = 1e-6
        for order in (-1, 1):
            for time, axis, restitution in [(0., 1, .76), (.12 * order, 2, .71)]:
                xyz = trajectory(params, time + np.array([-dt, 0, dt]), order)
                self.assertAlmostEqual(xyz[1, axis], RADIUS, places=7)
                before, after = np.diff(xyz[:, axis]) / dt
                self.assertLess(before, -1)
                self.assertAlmostEqual(-after/before, restitution, places=4)

    def test_both_orders_with_independent_holdouts(self):
        for key, name in [(-1, 'floor_then_glass'), (1, 'glass_then_floor')]:
            rows = flight(key)
            event, = audit(rows)['events']
            self.assertEqual(event['status'], 'hypothesis')
            self.assertEqual(event['order'], name)
            self.assertLess(abs(event['glassTime'] - 20/30), .01)
            self.assertLess(abs(event['floorTime'] - 20/30 - key*.16), .01)
            self.assertFalse(event['scoreEligible'] or event['confirmed'] or event['observed'])
            self.assertFalse(set(event['supportFrames']) & set(event['withheldFrames']))
            self.assertFalse(set(event['trials'][-1]['alternateHoldout']) & set(event['withheldFrames']))
            self.assertEqual({trial['centreShiftPx'] for trial in event['trials']}, {-8, 0, 8})
            self.assertEqual(event['evidenceReadyFrame'],
                             max(event['supportFrames'] + event['withheldFrames']) + 12)
            self.assertEqual([q['frame'] for q in event['modelOnly']],
                             list(range(event['exitFrame'] + 1, event['returnFrame'])))
            for q in event['modelOnly']:
                self.assertNotIn(q['frame'], [r['frame'] for r in rows])
                self.assertFalse(q['observed'] or q['scoreEligible'])

    def test_abstain_when_order_is_subframe_or_withheld_ray_disagrees(self):
        e, = audit(flight(1, .012))['events']
        self.assertEqual(e['status'], 'uncertain')
        self.assertNotIn('order', e)
        self.assertNotIn('modelOnly', e)
        rows = flight(-1)
        # The third centre after reappearance is omitted from both main fits.
        i = next(i for i in range(1, len(rows)) if rows[i]['frame'] > rows[i-1]['frame'] + 1)
        rows[i+2]['x'] += 25
        e, = audit(rows)['events']
        self.assertIn('pixel_error', e['reasons'])
        self.assertNotIn('order', e)
        self.assertNotIn('modelOnly', e)

    def test_input_contract_and_missing_halves(self):
        rows = flight(1)
        self.assertFalse(audit([])['events'])
        self.assertFalse(audit(rows[:10])['events'])
        for fields in [dict(x=150, y=100), dict(x=900, y=50), dict(readyFrame=0),
                       dict(provenance='predicted'), dict(scoreEligible=True), dict(label='other')]:
            with self.assertRaises(ValueError):
                audit([dict(rows[0], **fields)])
        with self.assertRaises(ValueError):
            audit([rows[0], rows[0]])


if __name__ == '__main__':
    unittest.main()
