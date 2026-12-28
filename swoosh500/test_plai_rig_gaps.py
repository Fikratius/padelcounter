"""Post-run checks on a tiny artificial 30 Hz direct replay."""
import json
import unittest

from swoosh500.plai_rig_eval import assess
from swoosh500.plai_rig_gaps import coverage, revised


class RigGapTests(unittest.TestCase):
    def setUp(self):
        self.window = dict(bounds=[0., 10.], labels=[
            dict(t=2., kind='point', confidence='high', side='near'),
            dict(t=7., kind='unclear', confidence='low', side=None, serve_t=6.)])
        self.extra = dict(t=7., kind='point', side='far', confidence='medium',
                          contact_t=5., serve_t=4.)
        self.point = [5.06, 12.075, .76]

    def scene(self, valid):
        return dict(source='PLAI', synthetic=True, physicalCapture=False, scoreEligible=False,
                    positions=[[i/30+.066, self.point if i in valid else None] for i in range(91)])

    def tick(self, i):
        return dict(t=i/30, readyAt=i/30+.3, scoreEligible=False, xyz=self.point, side=1,
                    camera='1:1', direction=[1., 0., 0.])

    def test_closed_source_frames_and_late_release(self):
        old, new = self.scene([0]), self.scene([0, 45, 60])
        result = coverage(self.window, old, new, [self.tick(60)], [self.tick(45)])
        first, second = result['windows']
        self.assertEqual((first['known'], first['originalXYZ'], first['extendedXYZ']), (1, 0, 1))
        self.assertEqual(second['originalXYZ'], 1)
        self.assertEqual((first['rangeWithin35cm'], first['angleWithin015rad']), (1, 1))
        self.assertEqual((first['rangeReadyByEnd'], first['angleReadyByEnd']), (0, 1))
        self.assertEqual(first['either'], 1)
        self.assertEqual(first['atLeastThreeTicksEither'], 0)
        self.assertNotIn('"t"', json.dumps(result))

    def test_missing_render_bad_bearing_and_future_do_not_count(self):
        scene = self.scene([51, 61])
        ranges = [self.tick(45), dict(self.tick(51), xyz=[5., 13., 1.]), self.tick(61)]
        bearings = [self.tick(45), dict(self.tick(51), direction=[1., .02, 0.]), self.tick(61)]
        report = coverage(self.window, scene, scene, ranges, bearings)
        self.assertEqual(report['angleTicksWithin015rad'], 1)
        self.assertEqual(report['rangeTicksWithin35cm'], 1)
        self.assertTrue(all(w['neither'] == 1 for w in report['windows']))

    def test_upgrade_is_independent_and_cannot_retime(self):
        updated = revised(self.window, [self.extra])
        self.assertEqual(self.window['labels'][1]['kind'], 'unclear')
        self.assertEqual(updated['labels'][1], dict(t=7., kind='point', confidence='medium',
                                                    side='far', serve_t=6.))
        call = dict(t=9., availableAt=9.5, scoreEligible=False, side='far')
        self.assertEqual(assess([call], self.window)['correct'], 0)
        self.assertEqual(assess([call], updated)['correct'], 1)
        for rows in ([self.extra, self.extra], [dict(self.extra, t=5.)], [dict(self.extra, t=2.)]):
            with self.assertRaises(ValueError):
                revised(self.window, rows)

    def test_reject_wrong_clock_and_replaced_anchor(self):
        old = self.scene([46])
        with self.assertRaises(ValueError):
            coverage(self.window, old, self.scene([]), [], [])
        with self.assertRaises(ValueError):
            coverage(self.window, old, old, [dict(self.tick(46), t=1.533)], [])


if __name__ == '__main__':
    unittest.main()
