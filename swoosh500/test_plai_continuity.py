"""Optical-only synthetic fixtures. No recording, rally times or reference scores."""
import unittest
import numpy as np

from swoosh500.plai_attempt_review import assess
from swoosh500.plai_close import observations
from swoosh500.plai_continuity import (
    additional, anchor_scans, blocked_return, brushed_tape, combine, doubles, review,
    validate_contacts)
from swoosh500.plai_flash_scene import Camera, POSE, project
from swoosh500.plai_formation import Detector
from swoosh500.test_plai_formation import jerseys, flight


def serve(t=2., **fields):
    base = dict(t=t, availableAt=t+1., server='black', imageSide='left', half='near',
                launch=dict(t=t), scoreEligible=False)
    return dict(base, **fields)


def decision(start=2., end=4., reason=None):
    info = dict(start=start, end=end, availableAt=end+2.3, reason=reason)
    event = dict(t=end, side='near', availableAt=end+2.3, evidence='motion', scoreEligible=False)
    return info, event if not reason else None


def synthetic_contacts(y):
    frames = np.arange(20, 56)
    t = frames/30-1.
    p = np.array([5., y, .035])
    xyz = (p+np.minimum(t, 0)[:, None]*[1, -2, -5]
           + np.maximum(t, 0)[:, None]*[.82, -1.64, 3.924])
    xyz[:, 2] -= 4.905*t*t
    track = np.c_[frames/30, project(Camera(POSE), xyz)]
    hits = [dict(frame=i, t=i/30, x=track[i-20, 1], y=track[i-20, 2],
                 availableAt=(i+23)/30, bounceSide='near' if y < 10 else 'far',
                 readyFrame=i+23, provenance='source_floor_candidate', scoreEligible=False,
                 preVelocity=[1, 3], postVelocity=[1, -2], impulse=5, residual=.1,
                 strength=3., supportFrames=list(range(i-8, i+9))) for i in (30, 54)]
    return track, hits


class Continuity(unittest.TestCase):
    def test_formation_direction_and_release(self):
        track = observations(flight())
        found, = list(additional(Detector(jerseys(), flight()), track))
        self.assertEqual((found['server'], found['imageSide']), ('black', 'right'))
        self.assertGreaterEqual(found['availableAt'], found['approach']+.52)
        self.assertEqual([found], list(additional(Detector(jerseys(), flight()),
                                                   track[track[:, 0] <= found['availableAt']-.4])))
        self.assertFalse(list(additional(Detector(jerseys(), flight()), track[:4])))
        linked, = list(anchor_scans([], [found], track, 10))
        self.assertEqual(linked['launch'], found['launch'])
        self.assertFalse(list(anchor_scans([], [serve(6., origin='approach')], track, 10)))

    def test_first_publication_wins(self):
        early, late = serve(), serve(2.1, availableAt=4.)
        self.assertEqual(list(combine([late], [early, serve(5.)])), [early, serve(5.)])
        for bad in (serve(scoreEligible=True), serve(availableAt=1)):
            with self.assertRaises(ValueError):
                list(combine([bad], []))

    def test_unconfirmed_and_late_start(self):
        groups = [decision(), decision(10., 15.), decision(25., 32.)]
        launches = [serve(2., availableAt=7.), serve(10.), serve(29.)]
        self.assertEqual([bool(e) for _, e in review(groups, launches, [], [], [])],
                         [False, True, True])
        self.assertEqual([bool(e) for _, e in review(groups, launches, [], [], [], strict=True)],
                         [False, True, False])

    def test_let_requires_diagonal_and_deflection(self):
        s = serve(half='far')
        a = dict(t=2.5, x=477, y=125, preVelocity=[1, 5], postVelocity=[1, 1], availableAt=3.3)
        b = dict(t=3., x=530, y=220, bounceSide='near', availableAt=3.8)
        self.assertTrue(brushed_tape(s, [a, b]))
        self.assertFalse(brushed_tape(s, [a, dict(b, x=420)]))
        self.assertFalse(brushed_tape(s, [dict(a, postVelocity=[1, 5]), b]))
        info, out = next(review([decision()], [s], [], [a, b], []))
        self.assertIsNone(out)
        self.assertEqual(info['reason'], 'possible_let')
        self.assertIsNotNone(next(review([decision()], [s], [], [a, dict(b, availableAt=7)], []))[1])

    def test_failed_return_vs_continuation(self):
        t = np.arange(75, 154)/30
        track = np.c_[t, t*0+510, np.interp(t, [2.5, 3., 4.], [105, 85, 145])]
        hit = dict(t=2.5, x=510, y=105, bounceSide='far', availableAt=3.3)
        _, e = next(review([decision(reason='short_unreturned')], [serve()], track, [hit], []))
        self.assertEqual((e['side'], e['evidence']), ('near', 'short_return_in_net'))
        self.assertIsNone(blocked_return(serve(), track, [dict(hit, x=450)], 4.))
        track[-1, 2] = 205
        self.assertIsNone(blocked_return(serve(), track, [hit], 4.))

    def test_two_floors_clean_holdout(self):
        for y in (5., 13.):
            track, hits = synthetic_contacts(y)
            validate_contacts(hits, 100)
            arc, = list(doubles(track, hits))
            self.assertLess(arc['fitLastFrame'], arc['withheldStartFrame'])
            self.assertAlmostEqual(arc['timeErrorS'], 0)
            self.assertFalse(arc['scoreEligible'])
            track[-4, 1] += 60
            self.assertFalse(list(doubles(track, hits)))
            self.assertFalse(list(doubles(track[:-10], hits)))

    def test_no_reference_or_future_frames(self):
        track, (a, b) = synthetic_contacts(5.)
        for bad in (dict(b, winner=1), dict(b, readyFrame=55), dict(b, supportFrames=[78]),
                    dict(b, availableAt=2.), dict(b, bounceSide='far'), a):
            with self.assertRaises(ValueError):
                validate_contacts([a, bad], 100)
        self.assertFalse(list(doubles(track, [a, dict(b, frame=46)])))
        self.assertFalse(list(doubles(track, [dict(a, bounceSide='far'), dict(b, bounceSide='far')])))

    def test_no_time_revision_from_late_or_conflicting_contact(self):
        pair = dict(t=3.9, first=3., bounceSide='far', availableAt=5.)
        for p, expected in [(pair, 3.9), (dict(pair, availableAt=7.), 4.),
                            (dict(pair, bounceSide='near'), 4.)]:
            e = next(review([decision()], [serve()], [], [], [p]))[1]
            self.assertEqual((e['side'], e['t']), ('near', expected))

    def test_service_review_keeps_unresolved_outcomes_and_abstentions(self):
        label = dict(t=4., kind='point', confidence='high', side='near', serve_t=2.,
                     server='near', shirt='black', imageSide='left')
        w = dict(bounds=[0, 20], labels=[label, dict(label, t=11., serve_t=9., side=None,
                                                      confidence='low')])
        result = assess(w, [decision()[1]], [serve(), serve(16.)])
        self.assertEqual(result['point']['correct'], 1)
        self.assertEqual(result['serve']['reviewed'], 2)
        self.assertEqual(result['serve']['joint'], 1)
        self.assertEqual(result['serve']['unpaired'], 1)
        with self.assertRaises(ValueError):
            assess(dict(w, labels=[label, label]), [], [])


if __name__ == '__main__':
    unittest.main()
