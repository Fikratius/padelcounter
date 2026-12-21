"""Rebound reconstruction from synthetic PARI pixels, without game labels."""
import copy
import unittest

import numpy as np

from .far_rebound import fit
from .physics import R, _advance, _floor_time, _to_plane
from .rear_gap import refine
from .recover_serves import recover
from .serve_fit import project


def _near(wall_first=True, separation=.55):
    """Project two measured branches. Neither impact is in the image."""
    first = (4.4, R, R+separation) if wall_first else (4.4, R+separation, R)
    incoming = np.array([1., -11., -7.])
    glass = [.90, -.73, .90]
    floor = [.86, .86, -.71]
    drag = .225
    between = incoming * (glass if wall_first else floor)
    delay = (_floor_time(first, between, drag) if wall_first else
             _to_plane(first[1], between[1], R, drag))
    second, v = _advance(first, between, delay, drag)
    outgoing = np.array(v) * (floor if wall_first else glass)
    positions, truth = [], {}
    tracks = [[], []]
    for t in np.arange(-18, 20)/30:
        at = 16.+t
        positions.append([at, None])
        if 0 <= t <= delay:
            continue
        p = (_advance(first, incoming, t, drag)[0] if t < 0 else
             _advance(second, outgoing, t-delay, drag)[0])
        u, w = project(p)
        if 0 < w < 540:
            tracks[int(t > 0)].append([at, u, w, 114, 83])
            truth[at] = p
    return dict(positions=positions), tracks, truth


class RearGapTests(unittest.TestCase):
    def test_selects_both_contact_orders_and_keeps_the_gap_empty(self):
        for wall_first in (True, False):
            with self.subTest(wall_first=wall_first):
                scene, tracks, truth = _near(wall_first)
                # Another object was misidentified as the ball between branches.
                scene['positions'][18][1] = [3., 12., 1.]
                original = copy.deepcopy(scene)
                recovered, log = refine(scene, tracks)
                entry, = log
                self.assertEqual(entry['order'], 'wall_first' if wall_first else 'floor_first')
                self.assertEqual(entry['missing'], [tracks[0][-1][0], tracks[1][0][0]])
                self.assertGreater(entry['samples'], 16)
                self.assertEqual(scene, original)
                for t, p in recovered['positions']:
                    if entry['start'] <= t <= entry['end'] and t in truth:
                        np.testing.assert_allclose(p, truth[t], atol=.02)
                    else:
                        self.assertIsNone(p)

    def test_protected_interval_inside_gap_blocks_both_branches(self):
        scene, tracks, _ = _near()
        scene['positions'][18][1] = [4., 7., 1.2]
        original = copy.deepcopy(scene)
        t = scene['positions'][18][0]
        self.assertEqual(refine(scene, tracks, protected=[(t, t)]), (original, []))
        self.assertEqual(scene, original)

    def test_protected_neighbour_survives_jump_removal(self):
        scene, tracks, _ = _near()
        recovered, log = refine(scene, tracks)
        i = next(i for i, (t, _) in enumerate(recovered['positions']) if t == log[0]['start'])-1
        scene['positions'][i][1] = [7., 18., 1.]
        t = scene['positions'][i][0]
        cleaned, _ = refine(scene, tracks)
        self.assertIsNone(cleaned['positions'][i][1])
        kept, log = refine(scene, tracks, protected=[(t, t)])
        self.assertEqual(len(log), 1)
        self.assertEqual(kept['positions'][i], scene['positions'][i])

    def test_ambiguous_corner_broken_branch_or_incompatible_pixels(self):
        scene, tracks, _ = _near(separation=.02)
        self.assertEqual(refine(scene, tracks), (scene, []))
        scene, tracks, _ = _near()
        broken = copy.deepcopy(tracks)
        del broken[0][-6:-4]
        self.assertEqual(refine(scene, broken), (scene, []))
        tracks[0][-6][1] += 20
        self.assertEqual(refine(scene, tracks), (scene, []))


def _far():
    """Independently integrate floor, far glass, floor between video frames."""
    drag = .225
    floor = np.array([.80, .80, -.74])
    first = (4.8, 16., R)
    v = np.array([-1.5, 13., 3.55])
    tb = _to_plane(first[1], v[1], 20-R, drag)
    glass, w = _advance(first, v, tb, drag)
    w = np.array(w)*[1., -.59, 1.]
    tc = tb+_floor_time(glass, w, drag)
    second, u = _advance(glass, w, tc-tb, drag)
    path, truth = [], {}
    for t in (np.arange(-18, 25)+.5)/30:
        if t < 0:
            p = _advance(first, v/floor, t, drag)[0]
        elif t < tb:
            p = _advance(first, v, t, drag)[0]
        elif t < tc:
            p = _advance(glass, w, t-tb, drag)[0]
        else:
            p = _advance(second, u*floor, t-tc, drag)[0]
        truth[19.+t] = p
        path.append([19.+t, *project(p)])
    return path, truth


class FarReboundTests(unittest.TestCase):
    def test_visible_arc_without_interpolating_absent_pixels(self):
        path, truth = _far()
        scene = dict(positions=[[t, None] for t, x, y in path])
        # A partial coloured track seeds extension through the native crop.
        tracks = [[[*row, 112, 82] for row in path[:5]]]
        raw = dict(schema='court-pixels-v1', featureWidth=960, mask=[0, 0, .301, .235],
                   rows=[[t, [], [], [[x, y, 9, 112, 82, 0]] if y >= 90 else []]
                         for t, x, y in path],
                   rear=[[t, [[2*x, 2*y, 70, 18]] if y < 90 else []] for t, x, y in path])
        raw['rows'][10][3] = []
        raw['rear'][10][1] = []
        recovered, report = recover(scene, raw, [], tracks, returns=True)
        entry, = report['returns']
        self.assertEqual(entry['kind'], 'far_glass_arc')
        self.assertGreater(entry['count'], 35)
        self.assertTrue(all(p is None for t, p in scene['positions']))
        for t, p in recovered['positions']:
            if t == path[10][0] or t > entry['end']:
                self.assertIsNone(p)
            else:
                np.testing.assert_allclose(p, truth[t], atol=.035)

    def test_reject_incomplete_discontinuous_or_inconsistent_arc(self):
        path, _ = _far()
        self.assertIsNotNone(fit(path))
        self.assertIsNone(fit(path[:-6]))
        self.assertIsNone(fit(path[:10]+path[12:]))
        path[9][1] += 10.
        self.assertIsNone(fit(path))
