"""Synthetic masked-camera tracks for offline cross-court and near-net fits."""
import unittest
import numpy as np
from .net_recovery import deflection, recover_arcs, transverse
from .physics import G, R, _advance, _q
from .return_fit import refine
from .serve_fit import project

DRAG = .225


def _flight(start=20., y=5., direction=1, vy=.45):
    origin = [5-3.5*direction, y, .85]
    velocity = [7*direction, vy, 5.1]
    times = np.arange(31)/30
    truth = np.array([_advance(origin, velocity, t, DRAG)[0] for t in times])
    return np.column_stack((start+times, project(truth))), truth, origin+velocity


def _deflected(start=5., x=5., outgoing_y=-1.7):
    """The net turn at index 7 precedes a floor impact at index 16."""
    turn = [x, 10-R, .78]
    duration = 9/30
    q = _q(duration, DRAG)
    vz = (R-turn[2]+G*(duration-q)/DRAG)/q
    incoming = [1.5, 16., -2.]
    outgoing = [.3, outgoing_y, vz]
    floor, arrival = _advance(turn, outgoing, duration, DRAG)
    rebound = np.array(arrival)*[.9, .9, -.7]
    times = np.arange(-7, 12)/30
    truth = np.array([
        _advance(turn, incoming if t < 0 else outgoing, t, DRAG)[0] if t <= duration
        else _advance(floor, rebound, t-duration, DRAG)[0] for t in times])
    return np.column_stack((start+times, project(truth))), truth, turn, incoming, outgoing


class NetRecoveryTest(unittest.TestCase):
    def test_transverse_gravity_scale_on_both_halves(self):
        for start, y, direction in [(0., 5., 1), (317.25, 16., -1)]:
            with self.subTest(y=y):
                track, truth, expected = _flight(start, y, direction)
                np.testing.assert_allclose(transverse(track), expected, atol=1e-5)
                measured = np.delete(track, 13, axis=0)
                measured[:, 1:] += np.random.default_rng(42).normal(0, .1, (len(measured), 2))
                (i, j, path, kind), = recover_arcs(track[:, 0], [measured])
                self.assertEqual((i, j, kind), (0, len(track), 'transverse_flight'))
                np.testing.assert_allclose(path, truth, atol=.05)

    def test_transverse_rejects_gaps_wrong_motion_and_bad_projection(self):
        track, _, _ = _flight()
        corrupt = track.copy()
        corrupt[15, 2] += 12
        for bad in (track[:12], np.delete(track, [12, 13, 14], axis=0), corrupt,
                    _flight(y=9.8)[0], _flight(vy=4.)[0], _flight(y=19.9)[0]):
            self.assertIsNone(transverse(bad))

    def test_hidden_net_turn_fit_stops_at_observed_floor(self):
        for start, x in [(1., 2.), (310.5, 8.)]:
            with self.subTest(x=x):
                tr, truth, point, incoming, outgoing = _deflected(start, x)
                hit, turn, v, w = deflection(tr[2:7], tr[8:17])
                self.assertAlmostEqual(hit, start, delta=.002)
                np.testing.assert_allclose(turn, point, atol=.005)
                np.testing.assert_allclose(v, incoming, atol=.5)
                np.testing.assert_allclose(w, outgoing, atol=.02)
                measured = np.delete(tr, 7, axis=0)
                (i, j, path, kind), = recover_arcs(tr[:, 0], [measured])
                self.assertEqual((i, j, kind), (2, 17, 'near_net_deflection'))
                np.testing.assert_allclose(path, truth[i:j], atol=.1)
                self.assertTrue(np.all(path[:, 1] <= 10-R+.001))

    def test_missing_floor_turn_large_gap_and_far_side_are_inconclusive(self):
        tr, *_ = _deflected()
        corrupt = tr.copy()
        corrupt[4, 1] += 13
        for bad in (tr[:17], np.delete(tr, [6, 7, 8], axis=0), corrupt,
                    _deflected(outgoing_y=1.5)[0], _deflected(outgoing_y=-5.)[0]):
            self.assertEqual(list(recover_arcs(tr[:, 0], [bad])), [])

    def test_recovered_arc_cannot_overwrite_a_protected_service(self):
        track, _, _ = _flight()
        ts = track[:, 0]
        scene = dict(positions=[[t, None] for t in ts])
        raw = dict(mask=[0, 0, .301, .235], featureWidth=960,
                   rear=[[t, []] for t in ts], rows=[[t, [], [], []] for t in ts])
        out, log = refine(scene, [track], [], raw=raw)
        self.assertEqual([r['kind'] for r in log], ['transverse_flight'])
        self.assertTrue(all(p is not None for t, p in out['positions']))
        self.assertTrue(all(p is None for t, p in scene['positions']))
        self.assertEqual(refine(scene, [track], [], raw=raw,
                                protected=[(ts[7], ts[9])]), (scene, []))


if __name__ == '__main__':
    unittest.main()
