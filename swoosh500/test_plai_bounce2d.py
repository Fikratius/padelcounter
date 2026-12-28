"""Synthetic floor contacts and causality checks for masked source tracks."""
import unittest

from .plai_bounce2d import detect, floor_half, last_bounce


def track(y=210., left=8., right=-4., dx=2., post_dx=1.7, lag=12, missing=(), outlier=None):
    for i in range(32):
        if i in missing:
            continue
        dt = i-14
        u = dx if dt < 0 else post_dx
        v = left if dt < 0 else right
        x = 480+dt*u
        height = y + dt*v + .14*dt*dt
        if i == outlier:
            x += 52
            height -= 41
        yield dict(frame=i, t=round(i/30,6), x=x, y=height, readyFrame=i+lag,
                   provenance='source_candidate', scoreEligible=False, appearance=.8)


class BounceTests(unittest.TestCase):
    def test_landing_side_and_unknown_net_band(self):
        for y,expected in [(104.,'far'),(153.,None),(235.,'near')]:
            event, = detect(track(y=y,left=4.,right=-3.))
            self.assertEqual(event['frame'],14)
            self.assertEqual(event['bounceSide'],expected)
            self.assertFalse(event['scoreEligible'])
            self.assertNotIn('side',event)
            self.assertNotIn('winner',event)
            self.assertLess(abs(event['y']-y),.5)
        self.assertIsNone(floor_half(105.,180.))

    def test_keeps_falling_in_image(self):
        event, = detect(track(y=290.,left=12.,right=1.5))
        self.assertGreater(event['postVelocity'][1],0)
        self.assertGreater(event['impulse'],6.)

    def test_occluded_or_outlying_centre(self):
        for missing,outlier in [((13,14,15),None),((),10),((),15)]:
            event, = detect(track(missing=missing,outlier=outlier))
            self.assertLessEqual(abs(event['frame']-14),1)
            self.assertTrue(set(event['supportFrames']).isdisjoint((*missing,outlier)))

    def test_abstain_when_evidence_missing_or_incompatible(self):
        self.assertEqual(list(detect(track(missing=tuple(range(11,18))))),[])
        self.assertEqual(list(detect(track(left=3.,right=3.,post_dx=2.))),[])
        self.assertEqual(list(detect(track(dx=8.,post_dx=-9.))),[])
        self.assertEqual(list(detect([])),[])
        self.assertEqual(list(detect(list(track())[:15],clock_frames=100)),[])

    def test_no_backdating_or_unjustified_end_flush(self):
        rows = list(track(missing=(25,26)))
        event, = detect(rows)
        self.assertEqual(event['readyFrame'],39)
        self.assertEqual(list(detect(rows[:25])),[])
        self.assertEqual(list(detect(rows[:25],clock_frames=37)),[])
        dense, = detect(rows[:25],clock_frames=38)
        self.assertEqual(dense['readyFrame'],37)
        self.assertEqual(list(detect(list(track())[:25]+[dict(rows[-1],frame=99,t=3.3,readyFrame=111)])),[])

    def test_prefix_equivalence(self):
        # Any complete prefix can be replayed independently. A later packet
        # cannot change a decision whose announced time is in that prefix.
        for lag in (12,15):
            rows = list(track(lag=lag,missing=(9,22,25,26)))
            whole = list(detect(rows,clock_frames=32+lag))
            self.assertEqual(whole[0]['readyFrame'],14+11+lag)
            for end in range(21+lag,30+lag):
                prefix = [r for r in rows if r['readyFrame']<end]
                available = [r for r in whole if r['readyFrame']<end]
                self.assertEqual(list(detect(prefix,clock_frames=end)),available)

    def test_latest_contact_must_be_available(self):
        event, = detect(track())
        self.assertIsNone(last_bounce([event],event['t'],event['availableAt']-.01))
        self.assertEqual(last_bounce([event],event['t'],event['availableAt']),event)
        self.assertIsNone(last_bounce([event],event['t']+2.,event['availableAt']+3.))

    def test_clock_and_mask_integrity(self):
        first,second = list(track())[:2]
        for change in (dict(readyFrame=16),dict(readyFrame=19),dict(t=1.),
                       dict(x=100.,y=110.),dict(x=710.,y=45.),dict(y=float('nan')),
                       dict(scoreEligible=True),dict(provenance='interpolated')):
            with self.assertRaises(ValueError):
                list(detect([first,dict(second,**change)]))
        with self.assertRaises(ValueError):
            list(detect([first,first]))
        with self.assertRaises(ValueError):
            list(detect([first],clock_frames=12))


if __name__ == '__main__':
    unittest.main()
