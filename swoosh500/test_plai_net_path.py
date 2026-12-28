"""Synthetic trajectories around a net viewed from both directions."""

import math
import unittest
from dataclasses import replace

from .plai_net_path import recover
from .plai_rig_exchange import Bearing
from .test_plai_rig_exchange import tape


def history(side):
    other = [Bearing(i / 30, -side, 30 - i, 10 + i) for i in range(9)]
    receive = [Bearing(0.9 + i / 30, side, 12, -5 + i) for i in range(9)]
    return other + receive


def flight(side, *, floor=False, height=0.56, lateral=1.8):
    # Gravity arc ending at t=2.5 either at the net or before the net.
    rows = []
    for i in range(15):
        dt = (15 - i) / 30
        d = 9 * dt + (1.4 if floor else 0)
        z = (0.0325 if floor else height) + 3.3 * dt - 4.905 * dt**2
        y = side * (lateral - 0.5 * dt)
        stereo = {"depth": d, "lateral": y, "height": z} if i < 6 or floor else {}
        rows.append(
            Bearing(
                2.5 - dt,
                side,
                math.degrees(math.atan2(y, d)),
                math.degrees(math.atan2(z - 0.76, math.hypot(d, y))),
                **stereo,
            )
        )
    return rows


class NetPathTests(unittest.TestCase):
    def test_late_monocular_descent_uses_the_earlier_stereo_scale(self):
        for side in (-1, 1):
            data = history(side) + flight(side)
            [call] = recover(tape(data))
            self.assertEqual(call["evidence"], "projected_net_stop")
            self.assertEqual(call["side"], "near" if side == 1 else "far")
            self.assertAlmostEqual(call["t"], 2.5)
            self.assertAlmostEqual(call["projectedHeight"], 0.56)
            self.assertFalse(call["confirmed"] or call["scoreEligible"])
            self.assertLess(call["lastSeen"], call["t"])
            self.assertGreater(call["availableAt"], call["t"])
            self.assertFalse(list(recover(tape(data, through=3.1))))
            self.assertEqual(
                list(recover(tape(data + [Bearing(4, -side, 0, 20)]))), [call]
            )

    def test_projection_refits_cannot_advance_the_release_clock(self):
        rows = history(1) + flight(1)
        full = tape(rows)
        [call] = recover(full)
        deadline = full.release(call["lastSeen"] + 0.25 + 0.7)
        self.assertEqual(call["availableAt"], deadline)
        self.assertEqual(list(recover(tape(rows, through=deadline - 0.2))), [call])
        self.assertFalse(list(recover(tape(rows, through=deadline - 0.24))))

    def test_floor_before_net_requires_low_stereo_observation(self):
        path = flight(1, floor=True)
        [call] = recover(tape(history(1) + path))
        self.assertEqual(call["evidence"], "projected_own_floor")
        self.assertAlmostEqual(call["t"], 2.5)
        hidden = [replace(p, height=math.nan) for p in path]
        self.assertFalse(list(recover(tape(history(1) + hidden))))

    def test_opposite_reply_before_fixed_deadline_vetoes_short_projection(self):
        rows = history(1) + flight(1, floor=True)
        # The ball is projected to land at 2.5. The opposing flight
        # starts after 2.5 + LOOK but is visible before the release.
        reply = [Bearing(i / 30, -1, 13, 14) for i in range(97, 100)]
        self.assertFalse(list(recover(tape(rows + reply))))

    def test_clear_shot_outside_post_serve_and_sustained_reply(self):
        reply = [Bearing(2.6 + i / 30, -1, 5, 15) for i in range(5)]
        for rows in (
            history(1) + flight(1, height=1.3),
            history(1) + flight(1, lateral=5.6),
            flight(1),
            history(1) + flight(1) + reply,
        ):
            self.assertFalse(list(recover(tape(rows))))

    def test_no_scale_or_mixed_tracks_are_rejected(self):
        rows = flight(-1)
        no_scale = [replace(p, depth=math.nan) for p in rows]
        wrong = [replace(p, az=-p.az) if i == 6 else p for i, p in enumerate(rows)]
        for path in (no_scale, wrong):
            self.assertFalse(list(recover(tape(history(-1) + path))))
