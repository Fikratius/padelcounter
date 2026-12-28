"""Checks for broken trajectories and isolating service attempts."""
import unittest

import numpy as np

from swoosh500.plai_play import (net_end, play, rear_return, repeat, settled, tape_recoil,
                        wrong_box)
from swoosh500.test_plai_formation import flight


def trace(start, ys, x=490):
    return np.array([(start+i/30, x, y) for i, y in enumerate(ys)], float)


def mesh(start=1., near=False):
    approach = np.linspace(250 if near else 65, 131 if near else 125, 18)
    return trace(start, [*approach, 135, 142, 148, *([150]*24)])


def serve(t, name='green'):
    return dict(t=t, availableAt=t+2.7, server=name, half='far', imageSide='left',
                serveSide='right', confidence='high', launch=dict(t=t), scoreEligible=False)


class PlayTest(unittest.TestCase):
    def test_approach_decides_the_side(self):
        for near, side in ((True, 'far'), (False, 'near')):
            track = mesh(near=near)
            self.assertEqual(settled(track, 1.6), side)
            self.assertEqual(net_end(track, 1., 2., 4.)[1], side)
            self.assertIsNone(net_end(track, 1., 2., 2.6))

    def test_do_not_award_a_crossing_or_a_rolling_spare(self):
        self.assertIsNone(settled(trace(1., np.linspace(60, 290, 60)), 1.6))
        self.assertIsNone(settled(trace(1., [149]*60), 1.6))
        a = mesh()
        a[22:40, 1] += 160
        self.assertIsNone(settled(a, 1.6))

    def test_lost_and_reacquired_after_the_tape(self):
        a = mesh()
        a[19, 2] = 170  # single outlying candidate
        a = np.delete(a, np.arange(20, 30), axis=0)
        self.assertEqual(settled(a, 1.6), 'near')
        a[-15:, 1] += 38
        self.assertIsNone(settled(a, 1.6))

    def test_sustained_recoil_requires_no_crossing(self):
        a = trace(0., [85]*10 + [101, 110, 133, 110, 89, 65] + [50]*65)
        self.assertEqual(tape_recoil(a, 0., 3., 5.)[1], 'near')
        a[30:35, 2] = 165
        self.assertIsNone(tape_recoil(a, 0., 3., 5.))

    def test_two_contacts_with_and_without_a_return(self):
        a = trace(0., [214]*15+[525]*5+[370]*14)
        hits = [dict(t=.1, bounceSide='near', y=215), dict(t=1., bounceSide='near', y=370)]
        self.assertEqual(rear_return(a, hits, 0., 3.)[1], 'far')
        a[23, 2] = 100
        self.assertIsNone(rear_return(a, hits, 0., 3.))

    def test_repeat_requires_same_server_lane_and_half(self):
        p, q = serve(1.), serve(9.)
        self.assertTrue(repeat(p, q))
        for delta in (dict(server='blue'), dict(half='near'), dict(serveSide='left'),
                      dict(serveSide=None), dict(t=24.), dict(t=2.)):
            self.assertFalse(repeat(p, dict(q, **delta)))
        self.assertFalse(repeat(None, p))

    def test_first_landing_not_a_later_bounce(self):
        hit = dict(t=1.7, x=410, bounceSide='near')
        good = dict(hit, t=1.45, x=565)
        self.assertTrue(wrong_box(serve(1.), [hit], 3.))
        self.assertFalse(wrong_box(serve(1.), [good, hit], 3.))
        self.assertFalse(wrong_box(serve(1.), [dict(hit, x=470)], 3.))
        self.assertFalse(wrong_box(dict(serve(1.), confidence='medium'), [hit], 3.))

    def test_empty_partial_and_invalid_sources(self):
        self.assertEqual(list(play([], [], [], 50)), [])
        self.assertEqual(list(play(flight(), [], [], 100)), [])
        with self.assertRaises(ValueError):
            list(play(flight(), [], [], 89))
        with self.assertRaises(ValueError):
            list(play([], [], [dict(scoreEligible=True)], 100))

    def test_two_failed_serves_only_award_one_point(self):
        # Two short approaches into the mesh, the server stays on the same side.
        def spots(t):
            return [dict(frame=round(30*u), x=x, y=y, readyFrame=round(30*u)+12,
                         provenance='source_candidate', scoreEligible=False) for u, x, y in mesh(t)]
        pixels = spots(2.) + spots(9.)
        detected = [serve(2.1), serve(9.1)]
        rows = list(play(pixels, [], detected, 490))
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0][1])
        self.assertEqual(rows[0][0]['reason'], 'possible_first_fault')
        self.assertTrue(rows[1][0]['repeated'])
        self.assertEqual(rows[1][1]['evidence'], 'possible_double_fault')
        self.assertEqual(rows[1][1]['side'], 'near')
        self.assertFalse(rows[1][1]['scoreEligible'])
        self.assertEqual(list(play(spots(2.), [], detected[:1], 190)), rows[:1])
        self.assertIsNone(list(play(pixels, [], [serve(2.1), serve(9.1, 'blue')], 490))[1][1])

    def test_late_serve_does_not_rewrite_a_decision(self):
        pixels = [dict(frame=round(30*u), x=x, y=y, readyFrame=round(30*u)+12,
                       provenance='source_candidate', scoreEligible=False) for u, x, y in mesh(2.)]
        self.assertEqual(list(play(pixels, [], [], 300)),
                         list(play(pixels, [], [dict(serve(2.1), availableAt=17)], 300)))


class ReviewTest(unittest.TestCase):
    def test_point_and_feed_compete_for_one_call(self):
        from swoosh500.plai_play_review import compare
        lab = [dict(t=2., side='near', kind='point', confidence='high'),
               dict(t=2.9, side=None, kind='feed', confidence='medium')]
        result = compare(lab, [dict(t=2.7, side='near')], [])
        self.assertEqual(result['point']['correct'], 0)
        self.assertEqual(result['feed']['matched'], 1)

    def test_serve_and_outcome_are_independent(self):
        from swoosh500.plai_play_review import compare
        lab = [dict(t=8., side='near', kind='point', confidence='medium',
                    serve_t=3., server='far')]
        result = compare(lab, [dict(t=7.8, side='far')], [serve(3.)])
        self.assertEqual(result['point']['matched'], 1)
        self.assertEqual(result['point']['correct'], 0)
        self.assertEqual(result['serve']['correctHalf'], 1)

    def test_separate_display_paths_and_both_row_orders(self):
        from swoosh500.plai_play_review import agreement
        labels = dict(review=[dict(t=2., kind='point', side='near', confidence='high'),
                              dict(t=12., kind='point', side='far', confidence='medium')])
        out = agreement(labels, [[(4., 0), (14., 1)], [(4., 1), (20., 1)]])
        self.assertEqual(out['visual']['matches']['blackWhiteTop'], [0, 2])
        self.assertEqual(out['visual']['matches']['greenBlueTop'], [0, 1])
        self.assertEqual(out['high']['matches']['time'], [1, 1])

    def test_ledger_digest_before_review(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from swoosh500.plai_play_review import run
        with TemporaryDirectory() as d:
            root = Path(d)
            (root/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Changed summary'):
                run(root, 'mistake', root/'missing.json')


if __name__ == '__main__':
    unittest.main()
