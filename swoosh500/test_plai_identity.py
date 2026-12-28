"""Synthetic moving and competing rays. No court, replay or team identifiers."""

import math
import unittest
from dataclasses import replace

from .plai_identity import Identity, follows
from .plai_rig_exchange import Bearing, bearing
from .test_plai_rig_exchange import tape


def ray(side, az, camera=0):
    a = math.radians(az)
    return {
        "camera": str(camera),
        "side": side,
        "direction": [side * math.cos(a), math.sin(a), 0],
        "observationId": str((side, camera)),
    }


class IdentityTests(unittest.TestCase):
    def motion(self, side=1, fps=30):
        return [Bearing(i / fps, side, 10 + 30 * i / fps, 0) for i in range(5)]

    def test_handoff_is_measured_mirrored_and_does_not_mutate_baseline(self):
        for side in (-1, 1):
            for fps in (30, 50):
                tracker = Identity()
                rows = self.motion(side, fps)
                for p in rows:
                    tracker.observe(p.t, [], p)
                self.assertIsNone(tracker.observe(5 / fps, [], None))
                rays = [ray(-side, 15), ray(side, 10 + 180 / fps)]
                picked = tracker.observe(6 / fps, rays, None)
                self.assertEqual(picked, bearing(6 / fps, [rays[1]]))
                original = tape(rows + [Bearing(1, side, 29, 0)])
                active = tracker.augment(original)
                self.assertEqual(len(original.rows), 6)
                self.assertEqual(active.through(0, 6 / fps), rows + [picked])
                self.assertIs(active.ready, original.ready)
                self.assertTrue(math.isnan(picked.depth))
                self.assertEqual(tracker.stats["linked"], 1)

    def test_two_moving_balls_cannot_break_a_tie(self):
        tracker = Identity()
        for p in self.motion(-1) + self.motion(1):
            tracker.observe(p.t, [], p)
        self.assertIsNone(tracker.observe(5 / 30, [ray(-1, 15), ray(1, 15)], None))
        self.assertEqual(tracker.stats["ambiguous"], 1)
        self.assertFalse(tracker.links)

    def test_mismatched_stereo_does_not_invent_range(self):
        tracker = Identity()
        for q in self.motion():
            tracker.observe(q.t, [], q)
        rays = [ray(1, -17), ray(1, 15, 1)]
        point = tracker.observe(5 / 30, rays, None)
        self.assertAlmostEqual(point.az, 15)
        self.assertTrue(math.isnan(point.depth))

    def test_no_resting_target_jump_backwards_or_stale_anchor(self):
        rows = self.motion()
        point = Bearing(5 / 30, 1, 15, 0)
        self.assertFalse(follows([replace(p, az=14) for p in rows], point))
        self.assertFalse(follows(rows, replace(point, az=9)))
        self.assertFalse(follows(rows, replace(point, t=0.6)))
        self.assertFalse(follows(rows[:2], point))
        depth = [replace(p, depth=8, height=1, lateral=1) for p in rows]
        self.assertFalse(follows(depth, replace(point, depth=2, height=1, lateral=1)))
        tracker = Identity()
        for p in rows:
            tracker.observe(p.t, [], p)
        for i in range(5, 26):
            q = tracker.observe(i / 30, [ray(1, 10 + i), ray(-1, 11)], None)
        self.assertIsNone(q)
        self.assertGreater(len(tracker.links), 0)

    def test_audit_isolates_distractors_from_the_true_stream(self):
        from .plai_identity_audit import Replay

        audit = Replay()
        old = [ray(-1, 7)]
        audit.observe(0, old, bearing(0, old))
        for i in range(1, 8):
            new = [ray(1, i + 10)]
            audit.observe(i / 30, new, bearing(i / 30, new))
        self.assertEqual(audit.online.stats["conflicts"], 0)
        self.assertEqual(audit.counts, {"retained": 3, "switched": 0, "declined": 0})
