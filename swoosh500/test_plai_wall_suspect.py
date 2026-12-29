"""Synthetic angular turns on both receiving halves and at both side walls."""

import unittest
from dataclasses import dataclass, replace
from math import nan

from .plai_wall_suspect import filter_suspect


@dataclass(frozen=True)
class Ray:
    t: float
    side: int
    az: float
    pitch: float
    depth: float = nan
    lateral: float = nan


class Tape:
    def __init__(self, rows):
        self.rows = rows
        self.times = [p.t for p in rows]
        self.ready = [t + 0.2 for t in self.times]

    def through(self, t0, t1):
        return [q for q in self.rows if t0 <= q.t <= t1]


def flight(side=1, flank=1):
    # An untriangulated descent, a small upward turn near the optical
    # horizon, then low stereo detections in the same corner.
    pitches = [
        9,
        7.4,
        6.1,
        4.3,
        2.3,
        1,
        -0.5,
        -0.2,
        0.1,
        0.5,
        0.7,
        0.9,
        1,
        0.9,
        0.7,
        0.4,
        0.1,
        -0.25,
        -0.85,
        -1.5,
        -2.25,
        -3.1,
        -3.45,
        -3.7,
    ]
    rays = [Ray(i / 30, side, flank * (46 - 0.8 * i), v) for i, v in enumerate(pitches)]
    for i in (-2, -1):
        rays[i] = replace(rays[i], depth=8.0, lateral=flank * 4.0)
    return rays, {
        "t": rays[-1].t,
        "start": 0,
        "availableAt": 1.2,
        "side": "far" if side < 0 else "near",
        "evidence": "low_after_return",
    }


class WallSuspectTest(unittest.TestCase):
    def test_symmetry_and_release_order(self):
        for side in (1, -1):
            for flank in (1, -1):
                rows, event = flight(side, flank)
                old = [{"availableAt": 1.6}]
                kept, removed = filter_suspect(Tape(rows), [event], old)
                self.assertEqual(kept, [])
                self.assertEqual(
                    removed,
                    [
                        dict(event, reason="airborne_uncertain", check="airborne_turn"),
                        *old,
                    ],
                )
                self.assertEqual(len(old), 1)
                self.assertNotIn("reason", event)

    def test_leave_resolved_or_unsupported_cases_alone(self):
        rows, event = flight()
        for change in [
            {"confirmed": True},
            {"impact": "wall"},
            {"manual": True},
            {"scoreEligible": True},
            {"serve": True},
            {"weakServe": True},
            {"availableAt": rows[-1].t + 0.19},
            {"evidence": "two_floor_turns"},
            {"side": "far"},
        ]:
            e = dict(event, **change)
            self.assertEqual(filter_suspect(Tape(rows), [e], []), ([e], []))

    def test_no_veto_for_floor_dip_gap_or_nearby_volley(self):
        rows, e = flight()

        def change(i, **kw):
            q = rows.copy()
            q[i] = replace(q[i], **kw)
            return q

        for altered in [
            change(6, pitch=-6),
            change(6, depth=4.0),
            change(6, side=-1),
            change(-1, lateral=1),
            change(-1, depth=nan),
            change(5, az=19),
            rows[:6] + rows[7:],
            change(8, pitch=-1.0),
        ]:
            self.assertEqual(filter_suspect(Tape(altered), [e], []), ([e], []))

    def test_after_publication_does_not_create_or_undo_veto(self):
        rows, e = flight()
        later = replace(rows[-1], t=1.4, side=-1)
        self.assertEqual(
            filter_suspect(Tape(rows), [e], []),
            filter_suspect(Tape(rows + [later]), [e], []),
        )
        self.assertEqual(filter_suspect(Tape(rows[:-1] + [later]), [e], []), ([e], []))
